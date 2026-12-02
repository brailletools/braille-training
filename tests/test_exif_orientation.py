"""
A photo stored sideways with an EXIF orientation tag must be turned upright before it is
tiled or cropped, because that is the frame its labels are drawn in. Synthetic inputs.
"""
import sys

import PIL.ExifTags
import PIL.Image
import pytest

import angelina_data
import braille_natural_data
import data_policy
import extract_crops
import prepare_yolo_dataset as pyd

UPRIGHT = (400, 300)
BOX = (300, 40, 340, 100)      # in the upright image; its right edge is past the stored width


def sideways_photo(path):
    """A white 400x300 picture with a red block at BOX, stored as 300x400 with orientation 8."""
    upright = PIL.Image.new('RGB', UPRIGHT, 'white')
    upright.paste((255, 0, 0), BOX)
    exif = PIL.Image.Exif()
    exif[274] = 8              # shown after a 90 degree counter-clockwise turn
    upright.transpose(PIL.Image.Transpose.ROTATE_270).save(path, exif=exif, quality=100)
    return path


def voc_xml(path, size, box=BOX):
    path.write_text(
        f'<annotation><size><width>{size[0]}</width><height>{size[1]}</height></size>'
        '<object><bndbox>' + ''.join(f'<{k}>{v}</{k}>' for k, v in
                                     zip(('xmin', 'ymin', 'xmax', 'ymax'), box))
        + '</bndbox></object></annotation>')
    return path


def is_red(pixel):
    r, g, b = pixel[:3]
    return r > 200 and g < 60 and b < 60


def test_detector_tiles_and_labels_are_in_the_upright_frame(tmp_path, monkeypatch):
    jpg = sideways_photo(tmp_path / 'photo.jpg')
    xml = voc_xml(tmp_path / 'photo.xml', UPRIGHT[::-1])      # <size> as stored, like img_42
    monkeypatch.setattr(pyd, 'gather', lambda *a: [
        ('braille_natural', tmp_path, pyd._braille_natural_cells, [(jpg, xml, 'train')])])
    monkeypatch.setattr(data_policy, 'check_training_files', lambda files, **_: None)
    out = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['prepare', '--single-class', '--no-negatives',
                                      '--box-shape', 'none', '--out', str(out)])
    pyd.main()

    [tile_path] = (out / 'images' / 'train').iterdir()
    [label_path] = (out / 'labels' / 'train').iterdir()
    with PIL.Image.open(tile_path) as tile:
        assert tile.size == UPRIGHT
        _, cx, cy, w, h = map(float, label_path.read_text().split())
        assert (cx * 400, cy * 300, w * 400, h * 300) == pytest.approx((320, 70, 40, 60), abs=0.01)
        assert is_red(tile.getpixel((round(cx * 400), round(cy * 300))))


def test_classifier_crops_are_cut_from_the_upright_image(tmp_path, monkeypatch):
    jpg = sideways_photo(tmp_path / 'photo.jpg')
    csv_path = tmp_path / 'photo.csv'
    fractions = (BOX[0] / 400, BOX[1] / 300, BOX[2] / 400, BOX[3] / 300)
    csv_path.write_text(';'.join(map(str, fractions)) + ';1\n')
    monkeypatch.setattr(angelina_data, 'ANGELINA', tmp_path)
    monkeypatch.setattr(extract_crops, 'angelina_entries',
                        lambda: [(jpg, csv_path, 'train', 'angelina', 'recto')])
    monkeypatch.setattr(data_policy, 'check_training_files', lambda files, **_: None)
    out = tmp_path / 'crops'
    monkeypatch.setattr(sys, 'argv', ['extract', '--sources', 'angelina', '--box-shape', 'none',
                                      '--out', str(out)])
    extract_crops.main()

    [crop_path] = (out / 'train').iterdir()
    with PIL.Image.open(crop_path) as crop:
        assert is_red(crop.getpixel((32, 32)))


@pytest.mark.parametrize(('size', 'box', 'message'), [
    ((500, 300), BOX, 'does not match'),
    (UPRIGHT, (300, 40, 401, 100), 'outside'),
])
def test_labels_that_do_not_fit_the_image_are_refused(tmp_path, size, box, message):
    xml = voc_xml(tmp_path / 'bad.xml', size, box)
    with pytest.raises(ValueError, match=message):
        braille_natural_data.load_voc_xml(xml, UPRIGHT)


@pytest.mark.parametrize('orientation', range(1, 9))
def test_size_from_the_header_matches_the_upright_image(tmp_path, orientation):
    path = tmp_path / 'photo.jpg'
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.Base.Orientation] = orientation
    PIL.Image.new('RGB', (40, 20)).save(path, exif=exif)

    assert pyd._upright_size(path) == pyd._open_upright(path).size
