---
name: inbox-drop
description: How to hand a note to Alfred by writing it into the main vault's inbox for the Curator to file. Use when asked to save, capture, or file something into the knowledge vault.
---

# Dropping a note into the inbox

Alfred's MCP tools are read-only apart from `vault_feedback`. To add knowledge,
write a Markdown file into the **main vault's** `inbox/` folder. The Curator
daemon picks it up on its next pass, files it, and only then does it become
visible to search and query.

## Rules
- One topic per file, a descriptive kebab-case filename, `.md` extension.
- Plain Markdown with a clear title line. The Curator decides type and location.
- Don't write anywhere else in the vault, and don't edit or delete filed records.
- Only the main vault's inbox is in scope. Ask before dropping into any other
  vault's inbox.
- Don't drop secrets, credentials, or anything an employer owns.

## The `alfred:source` tag
You may end the file with `<!-- alfred:source <tag> -->` to record where the
note came from. It is provenance only: the Curator does not read it, so it
does not route, deduplicate, or prioritise anything. Older notes that describe
this tag as a dedup or routing key are out of date (a reader was added once
and reverted). Don't count on it to dedupe: dropping the same note twice
files it twice.

## Expect a delay
A just-dropped note won't show up in `vault_query` or `vault_search` until the
Curator has filed it. That's normal.
