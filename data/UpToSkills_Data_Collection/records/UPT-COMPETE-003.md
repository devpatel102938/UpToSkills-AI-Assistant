# UPT-COMPETE-003 — Hackathons

## Product and route
- Product: UpToSkills Student Application / Public Website
- Navigation: Compete → Event Categories → Hackathons
- URL: https://uptoskills.com/hackathons
- Inspection date: 28 November 2026
- Evidence: Public page content inspection
- Status: Public listing structure and one event-detail layout inspected; live interactions pending

## 1. Page-level controls
- Search input: `Search events by title or description...`
- Hackathon/event cards in a long listing
- Each card exposes a `See More` action
- No separate filter control was exposed in the inspected page text. This does not prove that no filters exist in the rendered interface.

## 2. Event-card information
Cards display varying combinations of:
- Event logo/banner
- Event title
- Event status label, such as `Live` or `Expired`
- Organizer name
- Mode: online, offline or hybrid
- Registration deadline/date
- Prize amount or `N/A`, when shown
- Team-size range, when shown
- Short event description
- `See More` action

The listing includes a mixture of current/upcoming and expired events. The example titles, organizers, dates, status labels, prize values and team-size values are live event data and must not be stored as permanent platform knowledge.

## 3. Event detail area observed
The inspected page exposed a detail area for **Orbix — 48-Hour Global Open Innovation Hackathon**, organized by Makers Need More (MnM). This is a page snapshot example, not a permanent platform fact.

Visible summary information:
- Event title and organizer
- Virtual / public event labels
- Registration status (`Registration closed` in the inspected detail panel)
- Participation availability text (`No Limit` in this snapshot)

Visible tabs/sections:
- About
- Challenges
- Prizes
- FAQs
- Certificate

An `Expand` control appears near the Event Details area.

### About
The example event description includes its purpose, stages and participation information, followed by a `Read more` control.

### Challenges
The inspected example shows three challenge stages:
1. Problem & Innovation
2. Build & Implement
3. Demonstration & Impact

Each stage contains a description, submission requirements and evaluation criteria, with a `View More` control.

### Prizes
A prize-banner image is shown.

### FAQs
The visible questions include:
- Who can participate?
- What is the team size?
- Is the event online or offline?
- Do participants choose from predefined problem statements?
- How will projects be evaluated?

### Additional event information
The detail area also includes:
- Last date to register
- Location (in the inspected example, users are told to register to see the location/link)
- Registration fee
- Contact organiser / host member
- Participation eligibility
- Seat/participant limit
- Participation certificate
- QR code / mobile-app promotion for event updates

## 4. Dynamic data and privacy boundaries
Treat these as live event data, not permanent RAG facts:
- Event listings and titles
- Organizers and host contacts
- Live/expired/registration states
- Registration deadlines and event dates
- Mode and venue/link
- Prize amounts
- Team sizes and seat counts
- Event-specific descriptions, challenges, FAQs and certificates

Do not retain personal host/contact information or participant-specific details as shared knowledge unless separately approved and necessary. Prefer stable platform instructions over event-specific content.

## 5. Unknown interactions requiring verification
- Search matching behaviour
- Whether additional filters exist in the fully rendered interface
- `See More` behaviour and event-card navigation
- Event-detail `Expand` behaviour
- About `Read more` behaviour
- Challenge `View More` behaviour
- Whether all events have the same tabs (About, Challenges, Prizes, FAQs, Certificate)
- Registration workflow and authentication requirements
- Team creation/invitation and team-size validation
- Submission workflow and supported file/link formats
- Prize details and eligibility
- FAQ expand/collapse behaviour
- Certificate availability/download workflow
- Contact organiser action
- QR/mobile-app destination
- Pagination or additional event loading

## 6. Data-quality notes
- Page content is based on a public inspection snapshot dated 28 November 2026.
- The selected Orbix detail panel displays `Registration closed`, while its card also carries a `Live` label. Preserve these as distinct observed labels; do not assume they mean the same thing.
- A separate UpToSkills help guide describes common hackathon details as About, Challenges, Timeline, Prizes and FAQs. The currently inspected event detail exposes About, Challenges, Prizes, FAQs and Certificate; a Timeline tab was not visible in this event snapshot. Do not generalize tabs across every event without more evidence.
- Do not treat the sample event's content or any currently listed event as enduring platform policy.
