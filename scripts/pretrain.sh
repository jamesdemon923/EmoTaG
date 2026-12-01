#!/usr/bin/env bash
# Pre-training of the released checkpoint (run from the repository root):
#   1. multi-identity pre-training on the HDTF scenes in data/ (Wav2Vec2)  -> output/pretrain/chkpnt_ema_face_latest.pth
#   2. audio-to-motion part on public FLAME tracks (Whisper)               -> output/prior/chkpnt_ema_face_latest.pth
#      AUDIO_EXTRACTOR=wav2vec2 trains this part on Wav2Vec2 features (chkpnt_ema_face_wav2vec2.pth)
#
#   bash scripts/pretrain.sh <D5_unitalker_faceforensics++> <HDTF_TFHP-lmdb> <FLAME2020/generic_model.pkl>
#
# Data: the HDTF scenes of data/hdtf_pretrain_ids.txt (processed as in the README), and public FLAME tracks:
#   D5_unitalker_faceforensics++  https://github.com/X-niper/UniTalker#download-data
#   HDTF_TFHP-lmdb                https://github.com/DiffPoseTalk/DiffPoseTalk/tree/main/datasets/HDTF_TFHP
#   FLAME 2020 generic_model.pkl  https://flame.is.tue.mpg.de (basis of the tracks)
# data/audio_prior_exclude.txt keeps the evaluation speakers and recordings out of training.
# For multi-GPU pre-training, run pretrain_emotag_ddp.py with torchrun (same arguments).
#
# PRETRAIN=<checkpoint> skips step 1 and starts step 2 from that checkpoint.
# DATA, OUTPUT and PRIOR_DATA change the scene, output and prepared-track directories.
set -euo pipefail

usage='Usage: bash scripts/pretrain.sh <D5_unitalker_faceforensics++> <HDTF_TFHP-lmdb> <FLAME2020/generic_model.pkl>'
d5=${1:?$usage}
hdtf_tfhp=${2:?$usage}
flame2020=${3:?$usage}
data=${DATA:-data}
output=${OUTPUT:-output}
extractor=${AUDIO_EXTRACTOR:-whisper}
prior_data=${PRIOR_DATA:-data_prior/$extractor}
pretrain=${PRETRAIN:-}

missing=()
need() { eval "$1" || missing+=("$2"); }
need '[[ -f "$d5/train.json" && -d "$d5/train" && -d "$d5/val" ]]' \
  "$d5: unzip the UniTalker data release V1 and pass its D5_unitalker_faceforensics++ folder (https://github.com/X-niper/UniTalker#download-data)"
need '[[ -f "$hdtf_tfhp/data.mdb" && -f "$hdtf_tfhp/train.txt" && -f "$hdtf_tfhp/val.txt" ]]' \
  "$hdtf_tfhp: request HDTF_TFHP-lmdb from DiffPoseTalk (https://github.com/DiffPoseTalk/DiffPoseTalk/tree/main/datasets/HDTF_TFHP)"
need '[[ -f "$flame2020" ]]' "$flame2020: download the FLAME 2020 generic_model.pkl (https://flame.is.tue.mpg.de)"
need '[[ -n "${EMOTAG_FLAME_MODEL:-}" && -n "${EMOTAG_VHAP_ROOT:-}" ]]' "set EMOTAG_FLAME_MODEL and EMOTAG_VHAP_ROOT (README, Installation)"
need 'python -c "import lmdb, chumpy" 2>/dev/null' "pip install lmdb chumpy"
need '[[ $extractor == whisper || $extractor == wav2vec2 ]]' "AUDIO_EXTRACTOR=$extractor: use whisper or wav2vec2"
if [[ -z "$pretrain" ]]; then
  ids=$(grep -v '^#' data/hdtf_pretrain_ids.txt)
  absent=$(for id in $ids; do [[ -f "$data/$id/transforms.json" ]] || echo "$id"; done)
  need '[[ -z "$absent" ]]' "$(wc -w <<< "$absent") of $(wc -w <<< "$ids") HDTF scenes in data/hdtf_pretrain_ids.txt are not in $data/ \
(e.g. $(head -1 <<< "$absent")): process them as in the README (Datasets, Data Preparation)"
else
  need '[[ -f "$pretrain" ]]' "PRETRAIN=$pretrain does not exist"
fi
if (( ${#missing[@]} )); then
  printf 'Missing:\n'; printf '  - %s\n' "${missing[@]}"; exit 1
fi

if [[ -z "$pretrain" ]]; then
  # --iterations is per scene: 3600 over the 70 HDTF scenes is the paper's ~250K steps
  python pretrain_emotag.py -s "$data" -m "$output/pretrain" --scene_names_file data/hdtf_pretrain_ids.txt \
    --audio_extractor wav2vec2 --iterations 3600 --warm_up_iter_per_scene 1000 --w_flame_reg 1.0 --batch_size 1
  pretrain=$output/pretrain/chkpnt_ema_face_latest.pth
fi

python tools/prepare_audio_prior_data.py --source unitalker --root "$d5" --flame2020 "$flame2020" --out "$prior_data/d5" \
  --audio_extractor "$extractor"
python tools/prepare_audio_prior_data.py --source diffposetalk --root "$hdtf_tfhp" --flame2020 "$flame2020" \
  --out "$prior_data/hdtf_tfhp" --shards 4 --audio_extractor "$extractor"
python tools/train_audio_prior.py --stage 1 --init "$pretrain" --data "$prior_data/d5" "$prior_data/hdtf_tfhp" \
  --out "$output/prior/stage1.pth"
python tools/train_audio_prior.py --stage 2 --init "$output/prior/stage1.pth" --data "$prior_data/hdtf_tfhp" \
  --out "$output/prior/chkpnt_ema_face_latest.pth"
