import dagster as dg
import pytest


@pytest.fixture
def run_component():
    """Build real asset dependencies and return one materialization's data and metadata."""

    def run(component, ai, rows=None, *, load_context=None, partition=None):
        ctx = load_context or dg.ComponentTree.for_test().load_context
        assets = list(component.build_defs(ctx).assets)
        target = assets[0]
        if rows is not None:

            @dg.asset(key=next(iter(target.dependency_keys)), partitions_def=target.partitions_def)
            def source():
                return rows

            assets.append(source)
        result = dg.materialize_to_memory(
            assets, resources={component.resource_key: ai}, partition_key=partition
        )
        event = result.asset_materializations_for_node(target.op.name)[0]
        return result.output_for_node(target.op.name), {
            k: v.value for k, v in event.metadata.items()
        }

    return run
