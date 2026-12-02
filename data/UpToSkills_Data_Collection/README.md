# UpToSkills Platform Knowledge Collection

**Release:** v0.4.0  
**Collection date:** 29 November 2026  
**Purpose:** Source-attributed platform knowledge for the UpToSkills AI assessment assistant. The collection supports grounded answers about platform features and navigation to the correct page.

## Product scopes

1. **UpToSkills Student Application / Public Website** — 51 structured records.
2. **InternOps Portal** — 17 structured records, including the portal entry flow and authenticated intern workspace.

**Total: 68 structured records.** The two products are separate and linked only through the confirmed public internship-page entry to InternOps.

## Files

- `uptoskills_collection.json` — machine-readable source of truth; contains the records, product relationship map, `student_dashboard_navigation` and `internops_navigation`.
- `collection_status.md` — collection inventory, evidence limits, known relationships and pending verification.
- `records/` — one human-readable Markdown record for each structured record.
- `evidence/` — redacted evidence images retained from the Student Application collection. New InternOps screenshots are not bundled because the raw screenshots contain personal account details and private/dynamic records; generic observations are transcribed into JSON and Markdown.
- `CHANGELOG_v0.4.0.md` — release changes.

## Evidence and confidence rules

- Screenshot observations describe only what was visibly shown.
- Public-page observations describe the public page as inspected; changing values are labelled dynamic.
- User-confirmed navigation relationships are distinguished from independently tested button actions.
- A button label is not proof that the action works.
- Route-only records do not establish page content. Unknown fields and uninspected page bodies remain explicitly marked.
- Dynamic listings, rankings, deadlines, counters, account-specific status, ratings, timestamps, session states and private content must not be treated as stable shared facts.
- Do not infer truncated screenshot text or undocumented dropdown options.

## Product and privacy boundaries

- Keep Student Application and InternOps as distinct product contexts.
- Reuse canonical feature records for confirmed navigation aliases instead of duplicating pages.
- Retain only generic navigation, UI labels, form schemas, status categories and workflow descriptions.
- Exclude personal names, emails, account IDs, intern codes, photos, private tasks and submissions, meeting participants, individual attendance records, ratings/remarks, request contents, certificate records, notification histories, device identifiers and session timestamps.

## RAG usage

This collection is a grounded knowledge source, not a fine-tuning dataset. For questions about a feature whose page body or interaction remains unverified, the assistant should provide only the verified route/navigation context and clearly state the limitation. Fine-tuning examples, if later needed, should be designed and reviewed separately.
