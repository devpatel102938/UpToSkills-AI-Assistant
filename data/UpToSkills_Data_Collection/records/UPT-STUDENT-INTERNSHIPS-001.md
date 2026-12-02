# UPT-STUDENT-INTERNSHIPS-001 — Student Dashboard: My Internships

## Product
UpToSkills Student Application

## Navigation path
Student Dashboard → My Internships

## Source
- Page: https://uptoskills.com/student-dashboard/internships
- Inspection date: 28 November 2026
- Evidence: `evidence/UPT-STUDENT-INTERNSHIPS-001_my-internships.png` (redacted screenshot derived from the user-provided screenshot)

## Page purpose
The page is labelled **My Internships** and presents an internship-related account view. The visible **Application Status** filter and card-style content suggest that this area is intended to help a student review internship records and their progress. This purpose is inferred from the visible labels; no filter, card or status interaction was tested.

## Visible interface

### Dashboard navigation context
- **My Internships** is selected in the left-hand student-dashboard navigation.
- Other visible navigation labels include My Competitions, My Jobs, AI Practice Hub, My Leagues, Arena, My Events, Aura Rewards, Academics, My Certificate, Awards, Subscription and Refer & Earn.
- A **NEW** badge is visible beside Arena in this screenshot; treat badges as potentially dynamic.

### Search and filters
- Search input: the visible beginning of its placeholder reads `Search by internship title, company, or lo...`. The remainder is truncated and is not inferred.
- **Company** dropdown; visible default: `All Companies`.
- **Location** dropdown; visible default: `All Locations`.
- **Application Status** dropdown; visible default: `All Statuses`.

### Internship card/list area
- A card-style internship record is visible below the filter row.
- A vertical three-dot/ellipsis action control appears at the upper-right of the card.
- A compact progress/stage indicator is visible within the card.
- Individual card text and per-application stage values are excluded from the retained evidence because they may identify a student's private application history or current status.

### Header context
- Search icon, a balance/reward indicator, theme icon, notification icon, messages icon and profile avatar are visible in the page header.
- Account-specific values and identifying details are not retained.

## Dynamic and private information excluded
Do not store or turn into shared RAG facts any student's display name, email address, profile photo, account balance, profile-completion percentage, specific internship title/company, date, work location, application record, or per-application status/stage. The evidence image masks these areas.

## Unknowns / verification required
1. Exact full search placeholder and search-result behaviour.
2. Company, Location and Application Status dropdown options.
3. Whether filters can be combined and how/when they are applied.
4. Empty-state and multi-record list behaviour.
5. Card selection/details destination.
6. The three-dot menu actions.
7. Meaning and full set/order of progress or application stages.
8. Whether the page supports sorting, pagination or additional status views.
9. Any application-specific actions and their confirmation behaviour.

## Inspection limitation
An unauthenticated public retrieval of the supplied route returned generic UpToSkills platform overview content rather than the authenticated dashboard. The user-provided screenshot is therefore the evidence for the visible My Internships interface. No inaccessible or truncated content has been filled in by inference.

## Status
Authenticated dashboard route identified; visible My Internships controls documented from a user screenshot; interactive workflows and detailed application views remain unverified.

## Shared Student Dashboard navigation index (v0.3.0)
- The selected **My Internships** item appears in the user-provided Student Dashboard sidebar screenshot.
- The generic sidebar menu and mapped feature routes are catalogued in `UPT-STUDENT-DASHBOARD-001`.
- This remains the existing My Internships record; no duplicate record was created.

