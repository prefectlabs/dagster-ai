import dagster as dg

from .base import ComponentScaffolder, DescribedAsset


@dg.scaffold_with(ComponentScaffolder)
class LocateComponent(DescribedAsset):
    """Find passages in text or an object in an image."""

    example = dict(
        asset_key="payment_terms",
        upstream_asset_key="contracts",
        description="Payment terms",
        map=True,
    )
