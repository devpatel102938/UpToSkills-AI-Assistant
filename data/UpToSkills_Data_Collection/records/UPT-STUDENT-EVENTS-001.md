# UPT-STUDENT-EVENTS-001 — Student Dashboard: My Events

## Product and navigation
- Product: UpToSkills Student Application
- Path: Student Dashboard → Side Menu → My Events
- URL: https://uptoskills.com/student-dashboard/events

## Verified information
- The user identified this URL as the page opened from the **My Event / My Events** side-menu item.
- Public/unauthenticated inspection returned the generic UpToSkills marketing shell, not the authenticated dashboard page.
- Only the route and navigation label are verified for this dashboard view.

## Relationship to existing event records
- `UPT-COMPETE-002` — Public All Events (`/events`).
- `UPT-COMPETE-003` — Hackathons and sample event detail.
- `UPT-COMPETE-006` — Startupthon event detail.
- `UPT-COMPETE-007` — Public Excellence Awards.

**Keep the dashboard route separate from public `/events`.** Cross-reference the public event pages, but do not assume My Events means registrations, hosted events, saved events or applications.

## Unknowns
- Event-card/list fields and page sections.
- What relationship to an event is represented (registered, saved, hosted, invited or another state).
- Current/past/upcoming states and any filters.
- Search, sorting, pagination and empty states.
- Event detail, registration, cancellation or management actions.

## Assistant guidance
Use the supplied route when a user asks where to find My Events. Do not describe its contents or imply a specific registration/hosting workflow until screenshots or direct interaction evidence are added.
