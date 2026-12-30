import dagster as dg

from .base import ComponentScaffolder, DescribedAsset


@dg.scaffold_with(ComponentScaffolder)
class SegmentComponent(DescribedAsset):
    """Outline each matching object in an image."""

    example = dict(
        asset_key="parcel_masks",
        upstream_asset_key="warehouse_photos",
        description="parcel",
        map=True,
    )
