"""Run one TAIR text-spotting evaluation (TESTR or ABCNet v2) on a directory of restored images.

Runs INSIDE the spotter's conda env (TESTR_tair / abcnet_tair), started by looped_eval/ocr_tair.py
as `<env python> -I launch.py ...` from a private working directory:
  * -I keeps this file's directory off sys.path (so nothing here can shadow their modules) and
    ignores PYTHON* environment variables; bytecode writing is disabled below, so their checkout
    is never written to.
  * `adet` is imported from the env's develop install of the TAIR_eval checkout.
  * The repo's own tools/train_net.py is loaded by path (its `if __name__ == "__main__"` block does
    not run) and its main(args) is called exactly as `train_net.py --eval-only` would (one GPU:
    detectron2's launch() calls main directly in that case).
  * The dataset is registered at runtime with the repo's register_text_instances and the same
    metadata as builtin.py, under a name keeping the samtext_lvN / real_benchmark prefix that
    the evaluator matches by substring.
  * The evaluator writes temp_all_det_cors.txt, temp_det_results/, final_temp_det_results/,
    (full_final_temp_det_results/,) det.zip (det_full.zip) relative to the working directory:
    the private cwd keeps concurrent jobs apart. Ground truth and lexicon paths are absolute in
    their code. EVAL_DETAILS_DIR / EVAL_SAVE_DETAILS come from the caller's environment.
  * Path remap (--remap OLD=NEW): both repos hardcode ground-truth and lexicon paths, and their
    develop installs point, under /mnt/dataset1/hyunbin/TAIR_eval, which no longer exists (the tree
    is now at /mnt/nvme1n1/hyunbin/TAIR_eval). The repo is put on sys.path explicitly, and
    open / io.open / os.path.exists / os.path.isfile are wrapped IN THIS PROCESS ONLY so paths under
    OLD resolve under NEW. Every remapped path is printed once (TAIR_REMAP ...). No file of theirs
    is changed. A symlink OLD -> NEW would make this unnecessary.
Python 3.8 compatible (TESTR_tair).
"""
import argparse
import builtins
import importlib.util
import io
import os
import sys

sys.dont_write_bytecode = True


def install_remap(old, new):
    """Process-local path translation old/... -> new/... for open, io.open, os.path.exists/isfile."""
    old, new = old.rstrip('/') + '/', new.rstrip('/') + '/'
    seen = set()

    def tr(path):
        if isinstance(path, (str, os.PathLike)):
            sp = os.fspath(path)
            if isinstance(sp, str) and sp.startswith(old):
                out = new + sp[len(old):]
                if sp not in seen:
                    seen.add(sp)
                    print('TAIR_REMAP %s -> %s' % (sp, out), flush=True)
                return out
        return path

    def wrap(fn):
        def inner(path, *args, **kwargs):
            return fn(tr(path), *args, **kwargs)
        inner.__wrapped__ = fn
        return inner
    builtins.open = io.open = wrap(builtins.open)
    os.path.exists = wrap(os.path.exists)
    os.path.isfile = wrap(os.path.isfile)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--name', required=True, help='dataset name to register (keeps the GT prefix)')
    p.add_argument('--coco_json', required=True)
    p.add_argument('--image_root', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--use_lexicon', choices=['True', 'False'], default=None, help='TESTR only')
    p.add_argument('--check_only', action='store_true', help='import, register, build cfg and evaluator; no model')
    p.add_argument('--remap', default=None, metavar='OLD=NEW', help='process-local path translation')
    a = p.parse_args()
    if a.remap:
        old, new = a.remap.split('=', 1)
        install_remap(old, new)
    sys.path.insert(0, a.repo)  # their develop install points at the old location
    assert os.path.realpath(os.getcwd()) != os.path.realpath(a.repo), 'run from a private working directory'

    spec = importlib.util.spec_from_file_location('tair_train_net', os.path.join(a.repo, 'tools', 'train_net.py'))
    tn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tn)

    import adet
    from adet.data.builtin import metadata_text
    from adet.data.datasets.text import register_text_instances
    from detectron2.data import DatasetCatalog
    from detectron2.engine import default_argument_parser
    assert os.path.realpath(adet.__file__).startswith(os.path.realpath(a.repo)), (adet.__file__, a.repo)
    assert a.name not in DatasetCatalog.list(), 'dataset name already registered: ' + a.name
    register_text_instances(a.name, metadata_text, a.coco_json, a.image_root)

    opts = ['DATASETS.TEST', "('%s',)" % a.name, 'MODEL.WEIGHTS', a.weights, 'OUTPUT_DIR', a.output_dir]
    if a.use_lexicon is not None:
        opts += ['TEST.USE_LEXICON', a.use_lexicon]
    args = default_argument_parser().parse_args(['--eval-only', '--config-file', a.config] + opts)
    print('TAIR_LAUNCH adet=%s cwd=%s args=%s' % (adet.__file__, os.getcwd(), args), flush=True)

    if a.check_only:
        cfg = tn.setup(args)
        ev = tn.Trainer.build_evaluator(cfg, a.name, os.path.join(a.output_dir, 'inference'))
        evs = getattr(ev, '_evaluators', [ev])
        gt = [getattr(e, '_text_eval_gt_path', None) for e in evs]
        n = len(DatasetCatalog.get(a.name))
        import zipfile
        nz = [len(zipfile.ZipFile(g).namelist()) for g in gt if g]
        print('TAIR_CHECK gt_zip=%s gt_files=%s n_images=%d weights=%s weights_exist=%s'
              % (gt, nz, n, cfg.MODEL.WEIGHTS, os.path.isfile(cfg.MODEL.WEIGHTS)), flush=True)
        return
    tn.main(args)
    print('TAIR_LAUNCH_DONE', flush=True)


if __name__ == '__main__':
    main()
