import dagster as dg

from .base import ComponentScaffolder, ValueAsset


@dg.scaffold_with(ComponentScaffolder)
class ParseComponent(ValueAsset):
    """Read the pages and text of a PDF."""

    example = dict(
        asset_key="parsed_invoices",
        upstream_asset_key="invoice_files",
        map=True,
    )
