"""Validate actual replay CSVs for this three-competition batch."""
from pathlib import Path


def validate(task, path, data):
    import numpy as np
    import pandas as pd
    path, data = Path(path), Path(data)
    if task == 'traffic':
        columns = ['submission_id', 'task', 'speed_kmh', 'flow_vph', 'queue_pred', 'path_flow']
        template = data / 'kaggle_public/sample_submission.csv'
        count = 0
        import itertools
        for actual, expected in itertools.zip_longest(
                pd.read_csv(path, chunksize=250000), pd.read_csv(template, chunksize=250000)):
            if actual is None or expected is None or len(actual) != len(expected):
                raise ValueError('Traffic row count differs from official template')
            if list(actual.columns) != columns or actual[columns].isna().any().any():
                raise ValueError('Traffic columns or missing values')
            for key in ('submission_id', 'task'):
                if not np.array_equal(actual[key].to_numpy(), expected[key].to_numpy()):
                    raise ValueError('Traffic ID/task order differs')
            if not np.isfinite(actual[columns[2:]].to_numpy(float)).all():
                raise ValueError('Traffic nonfinite prediction')
            if (actual[['speed_kmh', 'flow_vph', 'path_flow']] < 0).any().any():
                raise ValueError('Traffic negative physical prediction')
            if not actual.loc[actual.task == 'queue', 'queue_pred'].isin([0, 1]).all():
                raise ValueError('Traffic queue must be binary')
            count += len(actual)
        if count == 0:
            raise ValueError('Empty traffic file')
        return {'valid': True, 'rows': count}
    if task == 'umud':
        expected = pd.read_csv(data / 'sample_submission.csv', sep=None, engine='python', encoding='utf-8-sig', dtype={'image_id': str})
        actual = pd.read_csv(path, dtype={'image_id': str})
        columns = ['image_id', 'pa_deg', 'fl_mm', 'mt_mm']
        if list(expected.columns) != columns or list(actual.columns) != columns or actual.image_id.duplicated().any():
            raise ValueError('UMUD columns or duplicate image IDs')
        # This competition's sample_submission contains two example rows only.
        # The released test images, not the example, define the complete ID set.
        test_ids = {p.name for p in (data / 'test_images_v2').rglob('*')
                    if p.is_file() and p.suffix.lower() in ('.tif', '.tiff', '.png', '.jpg', '.jpeg')}
        if not test_ids or set(actual.image_id) != test_ids or len(actual) != len(test_ids):
            raise ValueError('UMUD test ID coverage differs')
        if not np.isfinite(actual[columns[1:]].to_numpy(float)).all():
            raise ValueError('UMUD nonfinite prediction')
        return {'valid': True, 'rows': len(actual), 'example_rows': len(expected),
                'id_source': 'official released test_images_v2 inventory'}
    if task == 'filament':
        from pycocotools import mask
        actual = pd.read_csv(path, keep_default_na=False)
        if list(actual.columns) != ['filament_id', 'segmentation_rle'] or len(actual) == 0:
            raise ValueError('Filament columns or empty predictions')
        if actual.filament_id.duplicated().any():
            raise ValueError('Filament duplicate instance ID')
        folders = [p for p in data.rglob('test_images') if p.is_dir()]
        if not folders:
            raise ValueError('Official filament test images unavailable')
        test_ids = {p.stem for folder in folders for p in folder.iterdir() if p.suffix.lower() in ('.jpeg', '.jpg', '.png')}
        predicted = set()
        for row in actual.itertuples(index=False):
            image_id = row.filament_id.rsplit('_', 1)[0]
            if image_id not in test_ids:
                raise ValueError('Filament image ID outside test set')
            decoded = mask.decode({'counts': row.segmentation_rle.encode('ascii'), 'size': [2048, 2048]})
            if decoded.shape != (2048, 2048) or not decoded.any():
                raise ValueError('Filament empty/invalid instance; no evaluator-exploit masks')
            predicted.add(image_id)
        return {'valid': True, 'instances': len(actual), 'images_with_predictions': len(predicted),
                'test_images': len(test_ids), 'note': 'No-instance images are reported; coverage alone is not model quality.'}
    raise ValueError('Unknown task')
