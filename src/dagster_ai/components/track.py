import dagster as dg

from .base import ComponentScaffolder, DescribedAsset


@dg.scaffold_with(ComponentScaffolder)
class TrackComponent(DescribedAsset):
    """Follow objects through the frames of a video."""

    example = dict(
        asset_key="parcel_tracks",
        upstream_asset_key="dock_videos",
        description="parcel",
        map=True,
    )
