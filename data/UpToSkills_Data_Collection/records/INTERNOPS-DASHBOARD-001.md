# INTERNOPS-DASHBOARD-001 — InternOps: Intern Dashboard

## Source
- URL: https://internops.uptoskills.com/dashboard
- Access context: authenticated intern workspace.
- Evidence: user-provided screenshots dated 29 November 2026. Raw screenshots are not bundled because they contain account-specific content; generic interface details are transcribed here.

## Page overview
- Heading: **Intern Dashboard**.
- Description: “Track your attendance, ratings, tasks, and important shortcuts from one place.”
- Global header: sidebar toggle, back control, Homepage button, breadcrumb/page title, search input and keyboard shortcut hint, notifications indicator, theme toggle and profile menu.

## Sidebar navigation
### Main
- Dashboard — `/dashboard`
- Tasks — `/tasks`
- Completion Form — `/completion-feedback`
- Social Network (expandable): Feed & Discovery, Communities, Insights
- People (expandable; child entries were not captured)
- Meetings — `/meetings`

### Personal
- My Attendance — `/attendance`
- My Ratings — `/ratings`
- My Requests — route not supplied
- Notice Board — `/notices`
- My Certificates — `/my-certificates`
- Notifications — `/notifications`
- Profile — `/profile`
- Sessions — `/sessions`

## Dashboard sections
### Skill Leagues panel
Visible labels and controls include Skill Leagues, Domain, Prize Pool, How It Works, All 70+ Tracks, UptoSkills App and an expand/collapse control. Track cards show a track number, title, category/domain, XP reward, daily time commitment and Join Track action. Track catalogue values and available tracks are dynamic; screenshot examples are not treated as a permanent catalogue.

### News ticker
A news item is shown with a **Tech News** label and an **Open Feed** action. Destination and click behaviour were not tested.

### Summary cards
- **Present this month** — attendance-day summary.
- **My avg rating** — average rating out of 10.
- **Total ratings** — count of ratings.

### This month's attendance
Summary section describing current-month attendance, with categories:
- Present
- Absent
- Informed

The visible per-account counts are not retained.

### Quick Actions
- **Daily activity** — “Submit today's proof” → Tasks → Daily Activity (`INTERNOPS-TASKS-001`).
- **My tasks** — “View assignments” → Tasks → Task Workspace (`INTERNOPS-TASKS-001`).
- **My attendance** — “Track presence” → My Attendance (`INTERNOPS-ATTENDANCE-001`).
- **My ratings** — “Performance” → My Ratings (`INTERNOPS-RATINGS-001`).
- **My profile** — “Account details” → Profile (`INTERNOPS-PROFILE-001`).

## Shared component
The Skill Leagues panel is also visible on Completion Form, Meetings, Notice Board and My Certificates. It is a shared UI component, not a separate page per occurrence.

## Unknowns
- Search and keyboard shortcut behaviour.
- Homepage and back controls.
- Notifications, theme and profile menu actions.
- Track joining flow and external app destination.
- Open Feed destination.
- People submenu items.
- Dedicated My Attendance page content.

## Privacy
Do not retain dashboard metric values, attendance counts, ratings, task data, display name, avatar, email or other account values.

## Status
Dashboard interface and generic sidebar/quick-action structure documented from screenshots. Interactions are not independently tested unless explicitly noted above.
