"""Check public download contracts and retained toolkit/reader functionality.
检查公开下载约定及保留的工具包、读取功能。
"""
import hashlib
import importlib
import json
import os
import re
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from pycocotools import mask as mask_utils

project_dir = Path(__file__).resolve().parents[1]
# Load the adjacent command helpers without depending on the working directory.
# 定位项目中的命令辅助模块，不依赖启动目录。
sys.path.insert(0, str(project_dir / 'scripts'))
import download_hf_assets as hf
import wget_hf_demo_assets as wget


@pytest.fixture
def small_demo(tmp_path, monkeypatch):
    """Small cache fixture; production metadata stays unchanged.
    使用小型缓存夹具，不改生产元数据。
    """
    required = {}
    for relative, (_, digest) in hf.REQUIRED_DEMO_FILES.items():
        data = (json.dumps({'fx': 20, 'fy': 21, 'cx': 3, 'cy': 4}).encode()
                if relative.endswith('_camK.json') else b'known demo fixture')
        p = tmp_path / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        required[relative] = (len(data), hashlib.sha256(data).hexdigest() if digest else None)
    monkeypatch.setattr(hf, 'REQUIRED_DEMO_FILES', required)
    return tmp_path, required


def test_demo_preset_and_pinned_sdk_boundary(small_demo, monkeypatch):
    root, required = small_demo
    calls = []
    monkeypatch.setattr(hf, 'snapshot_download', lambda **kwargs: calls.append(kwargs) or str(root))
    monkeypatch.delenv('HF_ENDPOINT', raising=False)
    patterns = hf._patterns_for_presets(['demo'])
    assert set(patterns) == set(required)
    hf._run_download(str(root), patterns)
    assert calls[0]['revision'] == hf.HF_REVISION
    assert calls[0]['token'] is False
    assert calls[0]['repo_type'] == 'dataset'
    assert calls[0]['endpoint'] == 'https://huggingface.co'
    assert calls[0]['local_dir'] == str(root)
    assert json.loads((root / 'test_imgs_RGBD/000003_camera_matrix.json').read_text()) == [[20, 0, 3], [0, 21, 4], [0, 0, 1]]


@pytest.mark.parametrize('damage', ['missing', 'empty', 'truncated', 'wrong_digest', 'extra_checkpoint'])
def test_bad_cache_is_reported_without_camera_write_or_deletion(small_demo, damage):
    root, required = small_demo
    checkpoint = root / hf.CHECKPOINT_PATH
    camera = root / 'test_imgs_RGBD/000003_camK.json'
    camera_before = camera.read_bytes()
    extra = None
    if damage == 'missing':
        checkpoint.unlink()
    elif damage == 'empty':
        checkpoint.write_bytes(b'')
    elif damage == 'truncated':
        checkpoint.write_bytes(b'x')
    elif damage == 'wrong_digest':
        checkpoint.write_bytes(b'x' * required[hf.CHECKPOINT_PATH][0])
    else:
        extra = checkpoint.parent / 'README.txt'
        extra.write_text('unexpected file')
    with pytest.raises((FileNotFoundError, RuntimeError)):
        hf.validate_selected_demo(str(root), list(required))
    assert camera.read_bytes() == camera_before
    assert not (camera.parent / '000003_camera_matrix.json').exists()
    if extra:
        assert extra.read_text() == 'unexpected file'
    if damage != 'missing':
        assert checkpoint.exists()


def test_subset_validation_does_not_require_unselected_weights(small_demo):
    root, required = small_demo
    (root / hf.CHECKPOINT_PATH).unlink()
    selected = hf.validate_selected_demo(str(root), ['test_imgs_RGBD/000003_camK.json'])
    assert selected == ['test_imgs_RGBD/000003_camK.json']


def test_wget_pinned_tree_and_failure_are_not_partial_success(monkeypatch):
    assert wget.dataset_resolve_base('https://example.invalid').endswith('/resolve/' + hf.HF_REVISION)
    urls = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return b'[]'
    monkeypatch.setattr(wget.urllib.request, 'urlopen', lambda url, **kwargs: urls.append(url) or Response())
    assert wget.tree_api_dataset('test_imgs_RGBD', 'https://example.invalid') == []
    assert '/tree/' + hf.HF_REVISION + '/' in urls[0]
    def fail(*args): raise OSError('offline')
    monkeypatch.setattr(wget, 'tree_api_dataset', fail)
    with pytest.raises(RuntimeError, match='pinned resource tree'):
        wget.collect_dataset_manifest('https://example.invalid')


@pytest.mark.parametrize('mode', ['network_error', 'wrong_size', 'complete'])
def test_wget_replaces_existing_file_only_after_complete_download(tmp_path, monkeypatch, mode):
    dest = tmp_path / 'asset.bin'
    dest.write_bytes(b'old content')
    def run(args, check):
        if mode == 'network_error':
            raise subprocess.CalledProcessError(1, args)
        temporary = Path(args[args.index('-O') + 1])
        temporary.write_bytes(b'abc' if mode == 'complete' else b'x')
    monkeypatch.setattr(wget.subprocess, 'run', run)
    ok = wget.wget_file('https://example.invalid/asset', str(dest), expected_size=3)
    assert ok is (mode == 'complete')
    assert dest.read_bytes() == (b'abc' if mode == 'complete' else b'old content')


def test_retained_capture_reader_and_units(tmp_path):
    sys.path.insert(0, str(project_dir))
    reader = importlib.import_module('Refinement.refinement_group')
    assert cv2.imwrite(str(tmp_path / '000003_rgb.png'), np.zeros((4, 6, 3), np.uint8))
    assert cv2.imwrite(str(tmp_path / '000003_depth.png'), np.full((4, 6), 500, np.uint16))
    (tmp_path / '000003_camK.json').write_text(json.dumps({'fx': 10, 'fy': 11, 'cx': 2, 'cy': 1}))
    assert reader.list_capture_frame_names(str(tmp_path)) == ['000003']
    image, raw_depth, meter_depth, K = reader.load_capture_frame(str(tmp_path), '000003')
    assert image.shape == (4, 6, 3)
    np.testing.assert_array_equal(raw_depth, 500)
    np.testing.assert_allclose(meter_depth, 0.5)
    np.testing.assert_array_equal(K, [[10, 0, 2], [0, 11, 1], [0, 0, 1]])


def test_bundled_archives_keep_functional_sources_without_embedded_history():
    for archive in ['bop_toolkit.zip', 'blenderproc.zip']:
        with zipfile.ZipFile(project_dir / archive) as z:
            names = z.namelist()
            assert not any('.git' in Path(name).parts or '__pycache__' in Path(name).parts or name.endswith('.pyc') for name in names)
            if archive == 'bop_toolkit.zip':
                for name in ['scripts/eval_bop19_pose.py', 'scripts/eval_calc_errors.py', 'scripts/eval_calc_scores.py', 'bop_toolkit_lib/renderer.py']:
                    assert 'bop_toolkit/' + name in names
                assert 'BOP_PATH' in z.read('bop_toolkit/bop_toolkit_lib/config.py').decode()


@pytest.fixture(scope='module')
def bundled_toolkit(tmp_path_factory):
    root = tmp_path_factory.mktemp('scoring_toolkit')
    with zipfile.ZipFile(project_dir / 'bop_toolkit.zip') as archive:
        archive.extractall(root)
    return root / 'bop_toolkit'


def test_toolkit_readme_evaluators_have_working_help(bundled_toolkit):
    """Execute the documented entry files without datasets or evaluation models.
    执行文档中的实际入口，不需要数据集或评测模型。
    """
    readme = (bundled_toolkit / 'README.md').read_text()
    scripts = re.findall(r'python\s+(scripts/eval_bop\w+\.py)', readme)
    assert scripts
    for script in scripts:
        result = subprocess.run([sys.executable, str(bundled_toolkit / script), '--help'],
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert '--results_path' in result.stdout and '--result_filenames' in result.stdout


@pytest.mark.parametrize('compressed', [False, True])
def test_coco_scorer_accepts_exported_rle_without_rewriting_results(bundled_toolkit, tmp_path, compressed):
    """Run real COCO scoring on one perfect mask with exported placeholder boxes.
    使用真实 COCO 评分器检查导出 RLE 和占位边框，不改写原始结果文件。
    """
    dataset = tmp_path / 'data/lmo'
    scene = dataset / 'test/000002'
    scene.mkdir(parents=True)
    (dataset / 'test_targets_bop19.json').write_text(json.dumps([
        {'scene_id': 2, 'im_id': 3, 'obj_id': 1, 'inst_count': 1}]))
    binary = np.zeros((64, 64), np.uint8)
    binary[8:56, 8:56] = 1
    encoded = mask_utils.encode(np.asfortranarray(binary))
    encoded['counts'] = encoded['counts'].decode('ascii')
    rle = encoded if compressed else {'size': [64, 64], 'counts': [520] + [48, 16] * 47 + [48, 520]}
    gt = {'images': [{'id': 3, 'width': 64, 'height': 64}],
          'categories': [{'id': 1, 'name': 'object'}],
          'annotations': [{'id': 1, 'image_id': 3, 'category_id': 1, 'iscrowd': 0,
                           'bbox': [8, 8, 48, 48], 'area': 2304, 'segmentation': rle}]}
    (scene / 'scene_gt_coco.json').write_text(json.dumps(gt))
    results = tmp_path / 'seg2d_lmo-test.json'
    results.write_text(json.dumps([{'scene_id': 2, 'image_id': 3, 'category_id': 1,
                                   'score': 1.0, 'bbox': [-1, -1, -1, -1],
                                   'segmentation': rle, 'time': -1}]))
    original = results.read_bytes()
    env = os.environ.copy()
    env['BOP_PATH'] = str(tmp_path / 'data')
    evaluation = tmp_path / 'evaluation'
    command = [sys.executable, str(bundled_toolkit / 'scripts/eval_bop22_coco.py'),
               '--results_path', str(tmp_path), '--result_filenames', results.name,
               '--eval_path', str(evaluation), '--ann_type', 'segm']
    completed = subprocess.run(command, env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    score = json.loads((evaluation / results.stem / 'scores_bop22_coco_segm.json').read_text())
    assert score['AP'] == pytest.approx(1.0)
    assert score['AP_medium'] == pytest.approx(1.0)
    assert results.read_bytes() == original


@pytest.mark.parametrize('script,filename', [
    ('eval_calc_errors.py', 'det6d_lmo-test.csv'),
    ('eval_bop22_coco.py', 'seg2d_lmo-test.json'),
])
def test_scoring_copy_names_reach_the_correct_dataset_split(bundled_toolkit, monkeypatch, script, filename):
    """Run each real parser up to the dataset boundary, without scoring or rendering.
    运行真实解析器至数据集查询边界，不执行评分或渲染。
    """
    monkeypatch.syspath_prepend(str(bundled_toolkit))
    # The library is imported only after its archived files are extracted.
    # 工具库先从归档解压，再通过实际模块加载器导入。
    parameters = importlib.import_module('bop_toolkit_lib.dataset_params')
    observed = []

    def dataset_lookup(root, dataset, split, split_type=None):
        observed.append((dataset, split, split_type))
        raise RuntimeError('Dataset lookup reached')

    monkeypatch.setattr(parameters, 'get_split_params', dataset_lookup)
    monkeypatch.setattr(sys, 'argv', [script, '--result_filenames', filename])
    with pytest.raises(RuntimeError, match='Dataset lookup reached'):
        runpy.run_path(str(bundled_toolkit / 'scripts' / script), run_name='__main__')
    assert observed == [('lmo', 'test', None)]
