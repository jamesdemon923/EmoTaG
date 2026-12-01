"""Audio feature types."""
import os

AUDIO_FEATURE_FILES = {'wav2vec2': 'aud_w2v.npy', 'whisper': 'aud_whisper.npy'}


def feature_file(extractor: str) -> str:
    if extractor not in AUDIO_FEATURE_FILES:
        raise ValueError(f'--audio_extractor must be one of {sorted(AUDIO_FEATURE_FILES)}, got {extractor!r}.')
    return AUDIO_FEATURE_FILES[extractor]


def feature_path(scene_dir: str, extractor: str) -> str:
    return os.path.join(scene_dir, feature_file(extractor))


def matching_feature_file(path: str, extractor: str) -> str:
    """Features of a driving audio for the model's encoder: <stem>_whisper.npy <-> <stem>_w2v.npy."""
    want = feature_file(extractor)[len('aud'):]
    for other, name in AUDIO_FEATURE_FILES.items():
        suffix = name[len('aud'):]
        if other != extractor and path.endswith(suffix):
            alt = path[:-len(suffix)] + want
            if not os.path.exists(alt):
                raise SystemExit(f'[EmoTaG] {path} holds {other} features but the model uses {extractor}: '
                                 f'extract them with tools/extract_{extractor}_features.py ({alt}).')
            print(f'[EmoTaG] the model uses {extractor} features: reading {alt}')
            return alt
    return path


EXTRACTOR_KEY = 'audio_extractor'


def check_prior_extractor(state: dict, extractor: str, path: str = '', untagged: str | None = 'wav2vec2') -> dict:
    """Remove the audio-feature tag and stop if it does not match --audio_extractor (untagged: assumed extractor, None = no check)."""
    state = dict(state)
    tag = state.pop(EXTRACTOR_KEY, untagged)
    if tag is not None and tag != extractor:
        raise SystemExit(f'[EmoTaG] the motion prior {path} was trained on {tag} features: '
                         f'pass --audio_extractor {tag} (got {extractor}).')
    return state
