# Run the CLI and MCP with a separate data directory

This setup uses the unreleased source preview and the [MCP dependencies](../README.md#connect-an-agent). It lets the Git pipeline write to a workspace beside a read-only code checkout.

Set `remembrancer_code` to the absolute source checkout path and `remembrancer_data` to an existing writable directory. Create the workspace's `config.json` from [the example](../config.example.json) and set its identities and source ACLs.

```sh
(cd "$remembrancer_data" && python3 "$remembrancer_code/scripts/run.py" --ingest-git /path/to/your/repo --lint)
python3 "$remembrancer_code/retrieve/query.py" --root "$remembrancer_data" --as dana --q "release checklist"
```

Use an identity defined in the workspace config. The query prints the matching notes and their citations. A user sees a restricted note when their grants include one of its labels.

For stdio, set `REMEMBRANCER_DATA_ROOT` in the MCP client's server environment. Use the existing [stdio command and identity settings](../README.md#connect-an-agent) alongside it. The server resolves the code and workspace paths at startup. Restart the client connection when you change the workspace path.
