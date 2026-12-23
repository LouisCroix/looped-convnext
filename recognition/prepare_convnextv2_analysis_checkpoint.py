"""Adapt official Meta ConvNeXt V2 Tiny weights to the feature-analysis format."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from imagenet_recurrent_cnn_loop_eval import CHECKPOINT_FORMAT_VERSION, MODEL_FAMILY
from recurrent_cnn import RecurrentCNN

SOURCES = {
    "fcmae": ("https://dl.fbaipublicfiles.com/convnext/convnextv2/pt_only/convnextv2_tiny_1k_224_fcmae.pt",
              "b25eadb89ad634b5c925ea04cdacebafe3e462486baf9482dc2d832bb9af57ef"),
    "finetuned": ("https://dl.fbaipublicfiles.com/convnext/convnextv2/im1k/convnextv2_tiny_1k_224_ema.pt",
                  "b23c89e2e601d2459bc35f8fef1bf6a3e9c90ab44b2f5b2d1117b984ac7f89a4"),
}


def adapt_state_dict(weights):
    """Rename parameters and reshape sparse GRN affine tensors without changing values."""
    converted = {}
    for key, value in weights.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Non-tensor source parameter: {key}")
        parts = key.split('.')
        if key.startswith('downsample_layers.'):
            stage = int(parts[1])
            prefix = 'stem' if stage == 0 else f'features.{2*stage-1}'
            target = prefix + '.' + '.'.join(parts[2:])
        elif key.startswith('stages.'):
            target = f'features.{2*int(parts[1])}.stage.' + '.'.join(parts[2:])
        elif key.startswith('norm.'):
            target = 'head_norm.' + key[len('norm.'):]
        elif key.startswith('head.'):
            target = key
        else:
            raise ValueError(f"Unrecognized official parameter: {key}")
        if '.grn.' in target:
            value = value.reshape(1, 1, 1, -1)
        if target in converted:
            raise ValueError(f"Duplicate converted parameter: {target}")
        converted[target] = value
    head_keys = {'head.weight', 'head.bias', 'head_norm.weight', 'head_norm.bias'}
    present = head_keys.intersection(converted)
    if present and present != head_keys:
        raise ValueError(f"Incomplete classifier/norm: {sorted(present)}")
    return converted, not present


def build_analysis_model(checkpoint, spec):
    model = RecurrentCNN(spec.stage_depths, spec.training_stage_repeats,
                         num_classes=spec.num_classes, convnext_version=spec.convnext_version,
                         conv_model=spec.conv_model, drop_path_rate=spec.drop_path_rate,
                         midloop=spec.midloop)
    if checkpoint.get('analysis_source', {}).get('encoder_only'):
        # FCMAE publishes no classifier or terminal norm. Neither is used by
        # spatial-feature tasks, so do not fabricate randomly initialized weights.
        model.head = torch.nn.Identity()
        model.head_norm = torch.nn.Identity()
    model.load_state_dict(checkpoint['model'], strict=True)
    return model


def prepare(source, output, kind, data_root, overwrite=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError('Source and adapted checkpoint must differ')
    if output.exists() and not overwrite:
        raise FileExistsError(f'{output}; use --overwrite to replace the adapted checkpoint')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    url, expected = SOURCES[kind]
    if digest != expected:
        raise ValueError(f'Official {kind} file SHA256 mismatch: {digest}')
    original = torch.load(source, map_location='cpu', weights_only=False)
    weights, encoder_only = adapt_state_dict(original['model'])
    if encoder_only != (kind == 'fcmae'):
        raise ValueError('Checkpoint classifier presence does not match the selected source')
    provenance = dict(kind=kind, url=url, original_path=str(source), sha256=digest,
                      encoder_only=encoder_only, source_weight_role='FCMAE encoder' if encoder_only else 'published fine-tuned EMA',
                      normalization='official dense GRN for inference; sparse affine tensors reshaped without value changes',
                      original_tensors=len(original['model']), adapted_tensors=len(weights))
    checkpoint = dict(format_version=CHECKPOINT_FORMAT_VERSION, model_family=MODEL_FAMILY,
                      epoch=original.get('epoch'), model=weights, analysis_source=provenance,
                      config=dict(architecture=dict(arr1=[3, 3, 9, 3], arr2=[1, 1, 1, 1],
                                  convnext_version=2, conv_model='t', midloop=0),
                                  training=dict(image_size=224, data_root=str(Path(data_root).resolve())),
                                  dataset=dict(num_classes=1000)))
    from imagenet_recurrent_cnn_loop_eval import checkpoint_spec
    model = build_analysis_model(checkpoint, checkpoint_spec(checkpoint, sweep_mode=None))
    provenance['backbone_parameters'] = sum(p.numel() for p in model.parameters())
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(output)
    output.with_suffix('.source.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Prepared {kind}: {output}; encoder_only={encoder_only}; repeats=(1,1,1,1)')
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--kind', choices=tuple(SOURCES), required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    prepare(args.source, args.output, args.kind, args.data_root, args.overwrite)


if __name__ == '__main__':
    main()
