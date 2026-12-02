# Changelog — v0.4.0

**Date:** 29 November 2026

## Added — InternOps authenticated workspace

- Expanded `INTERNOPS-PORTAL-001` from a public shell entry into the public-to-authenticated portal entry-flow overview.
- Added `INTERNOPS-DASHBOARD-001` — dashboard sections, sidebar, shared Skill Leagues component, metric labels, attendance summary and quick actions.
- Added `INTERNOPS-TASKS-001` — Task Workspace, Daily Activity and Task History.
- Added `INTERNOPS-COMPLETION-FORM-001` — locked completion feedback state and confirmed return-to-dashboard navigation.
- Added `INTERNOPS-SOCIAL-FEED-001`, `INTERNOPS-SOCIAL-COMMUNITIES-001` and `INTERNOPS-SOCIAL-INSIGHTS-001` — Social Network hierarchy and user-confirmed canonical navigation aliases.
- Added `INTERNOPS-MEETINGS-001` — search, status/date filters, view controls and table schema.
- Added `INTERNOPS-ATTENDANCE-001` — My Attendance route and sidebar placement; dedicated page body remains pending.
- Added `INTERNOPS-RATINGS-001` — summary metrics, Detailed Reviews, Weekly Scorecard and Dashboard metric relationship.
- Added `INTERNOPS-REQUESTS-001` and `INTERNOPS-REQUEST-CREATION-001` — Portal Requests list and Create New Request form schema.
- Added `INTERNOPS-NOTICE-BOARD-001` — notice categories, search and empty state.
- Added `INTERNOPS-CERTIFICATES-001` — read-only My Certificates page and empty state.
- Added `INTERNOPS-NOTIFICATIONS-001` — All/Unread/Read filters, bulk and individual controls, generic message patterns and a formatting anomaly note.
- Added `INTERNOPS-PROFILE-001` and `INTERNOPS-SESSIONS-001` — profile schema, Active Sessions link and shared Sessions destination.
- Added a separate `internops_navigation` route map and cross-product relationship metadata.

## Updated — UpToSkills Student Application

- Updated `UPT-DISCOVER-001` with the two visible Intern Portal entry labels on the internship landing page and its link to `https://internops.uptoskills.com/`.
- Updated `UPT-HOME-001` with the user-confirmed Home bottom-navigation transition from the public internship landing page to the main homepage.
- Preserved the six public-site bottom-navigation labels (Home, Jobs, Leagues, Compete, Discover, Enterprise) as distinct from the InternOps sidebar.

## Reused / linked instead of duplicated

- Communities from Social Network sidebar and Feed & Discovery page use one canonical record.
- Insights from Social Network sidebar and Feed & Discovery page use one canonical record.
- Sessions reached through Profile → Active Sessions → Review and Personal → Sessions use one canonical record.
- Dashboard Quick Actions cross-reference existing InternOps records.
- Skill Leagues panel appearances are treated as a shared component.
- Portal Requests list and its create modal are separate, linked records.

## Cleanup and privacy

- Consolidated duplicate case-variant Jobflow Markdown files into the canonical `UPT-JOBFLOW-001.md` record.
- Removed duplicated root/nested collection copies and the unrelated update utility from the final archive; one canonical collection tree is included.
- Raw InternOps screenshots are not bundled because they contain personal account information, private records or dynamic session/notification details. Generic UI and workflow observations are retained in the records.
- Personal values, account identifiers, individual ratings/remarks, private task data, notification contents and device/session details are excluded.

## Inventory

- UpToSkills Student Application / Public Website: 51 structured records.
- InternOps Portal: 17 structured records.
- **Total: 68 structured records.**
