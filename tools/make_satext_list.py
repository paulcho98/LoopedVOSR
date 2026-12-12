"""Write the SA-Text train image list (one absolute path per line, sorted) and the dataset
config txt read by train_vosr_distill.load_dataset_config ("<list path>, <repeat>")."""
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('--root', default='/mnt/nvme1n1/unit_dataset/satext/train')
parser.add_argument('--list_out', default='/mnt/sde/hyunbin/LoopedVOSR/data/satext_train_list.txt')
parser.add_argument('--config_out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         '..', 'configs', 'looped', 'satext_train_dataset.txt'))
parser.add_argument('--expected', type=int, default=105328)
args = parser.parse_args()

paths = sorted(os.path.join(os.path.abspath(args.root), f) for f in os.listdir(args.root)
               if f.lower().endswith(('.jpg', '.jpeg')))
assert len(paths) == args.expected, f"found {len(paths)} images, expected {args.expected}"
os.makedirs(os.path.dirname(args.list_out), exist_ok=True)
with open(args.list_out, 'w') as f:
    f.write('\n'.join(paths) + '\n')
with open(os.path.abspath(args.config_out), 'w') as f:
    f.write(f'{os.path.abspath(args.list_out)}, 1\n')
print(f'{len(paths)} paths -> {args.list_out}; config -> {os.path.abspath(args.config_out)}')
