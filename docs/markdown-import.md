# Import a local Markdown file

This command first appears in the unreleased source preview. Run it from that checkout on Linux or macOS after the [quick start](../README.md#quick-start). Each workspace needs its own `config.json`. Set `acl_defaults.upload` to the intended nonempty list of existing team labels. For the fictional demo workspace, use `["eng"]`.

```sh
python3 scripts/import_markdown.py --root /path/to/workspace --source-root /path/to/local-docs --namespace team-handbook runbooks/queue.md
```

The command accepts a regular UTF-8 Markdown file up to 256 KiB below the source directory. The source directory and relative path components must be free of symlinks. Keep the namespace stable for this directory.

This import distills locally without a model. A workspace with `distill.verify` or `distill.auto_create_project` enabled refuses the command before appending any event.

The receipt reports the upload event ID and the number of new events. Repeating the command with the same file yields `0 new event`. Once the workspace's admission and trust rules allow the note, a team member with a matching label can find it by search or direct retrieval and cite its event. The local distiller generates an excerpt. The validated event holds the source text with credential redaction and the relative path as provenance.

Editing a file creates a separate immutable event. Review earlier revisions through workspace governance when access must be revoked. A different ACL for an existing revision is refused. Content that triggers the sensitivity rule requires an upload ACL that includes `secrets` and follows the workspace's approval policy. If the command stops after appending an event, rerun it with the same workspace and source arguments to finish distillation.
