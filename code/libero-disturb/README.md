# LIBERO-Disturb

LIBERO-Disturb evaluates recovery under ten types of mid-execution disturbance while retaining the native LIBERO success criteria.

| Integration | Benchmark source and case schedules |
| --- | --- |
| Encore | [Disturbance runtime](../encore/main/runtime/mild_injector_ext.py), [scheduled runs](../encore/reproduce.py), and [path obstruction](../encore/main/run_board_insert.py) |
| Encore targeted object bump | [Injector](encore/target_contact_bump.py) and [90 scheduled cases](cases/encore-targeted-object-bump.json) |
| RPent through PyRUA | [Disturbance runtime](../pyrua/runtime/native/pyrua_avoidance_adapter/collision_guardian/unified_disturbances.py), [seed 51 schedule](cases/rpent-seed51.json), and [arm retraction rerun](cases/rpent-arm-retraction-seed51.json) |

The paired RPent schedules preserve the task language, seeds, and intervention bindings from the experiment archive. The seed 51 plan contains 281 scheduled pairs. The arm retraction rerun covers 30 of those pairs. Scheduled cases and successfully completed trials are distinct counts.

From the repository root, validate the Encore programs and schedules and the paired RPent case definitions with Python.

```sh
python code/libero-disturb/check.py
```

For simulator runs, see the [Encore](../encore/README.md) and [PyRUA](../pyrua/README.md) setup instructions for their external runtime, assets, and model services.
