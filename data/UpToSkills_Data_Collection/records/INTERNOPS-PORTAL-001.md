# INTERNOPS-PORTAL-001 — InternOps Portal: Public Entry and Authenticated Workspace

## Product
InternOps Portal — Workforce & Operations Platform. This is a separate product from the UpToSkills Student Application / public website.

## Entry flow
1. Public internship landing page: https://uptoskills.com/intern-with-uptoskills (`UPT-DISCOVER-001`).
2. The page shows an orange banner and a hero-area link with the label **Already an intern? Go to the Intern Portal** / **Click here to go to the Intern Portal**.
3. The link destination is https://internops.uptoskills.com/.
4. The authenticated intern workspace was inspected at https://internops.uptoskills.com/dashboard (`INTERNOPS-DASHBOARD-001`).

## Portal identity
- Name: InternOps
- Subtitle: Workforce & Operations Platform
- UpToSkills branding/logo.

## Authenticated workspace sections recorded
- Dashboard
- Tasks
- Completion Form
- Social Network: Feed & Discovery, Communities, Insights
- People (expandable; child items not captured)
- Meetings
- Personal: My Attendance, My Ratings, My Requests, Notice Board, My Certificates, Notifications, Profile, Sessions

## Important product boundary
The six-item bottom navigation on the public UpToSkills website — Home, Jobs, Leagues, Compete, Discover and Enterprise — is not the InternOps sidebar. The public internship landing page links to InternOps as a separate authenticated workspace.

## Unknowns
- The user mentioned an entry/portal screen with two buttons, but their labels and destinations were not captured in a screenshot; do not infer them.
- Login form fields and authentication validation were not collected.
- The assistant did not independently execute authenticated actions; button actions remain pending unless the user confirmed a destination.

## Privacy
Do not retain intern names, email addresses, intern codes, phone numbers, photos, individual task data, meeting participants, attendance histories, ratings, requests, notifications, certificate records, device identifiers or session timestamps. Use only generic UI and workflow knowledge.

## Status
Portal identity, public internship-page entry point and authenticated dashboard entry are documented. Authenticated page records are cross-referenced separately.
