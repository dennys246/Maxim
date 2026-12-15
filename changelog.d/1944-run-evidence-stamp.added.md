- **Sim reports carry a run-evidence stamp** (#1944): `report.provenance["run_evidence"]` holds the fixed set of keys
  an experiment fence reads to decide whether a run was a clean sim (sealing, call accounting, the input channels,
  where the AUT's state came from, and digests of the data home's stores). Every value starts as `null` and is
  set only from what the run can prove. This change fills `boot_stores_sha256` for runs a harness spawned
  (`MAXIM_HARNESS_RUN_ID` set; other runs skip the walk of the data home and stamp `null`); later changes fill the
  rest. The provenance schema is now 4. `maxim.utils.store_digest` (stdlib only, also loadable by path from
  `scripts/_store_digest.py`) is the one definition of the stores digest and its exclusion list.
