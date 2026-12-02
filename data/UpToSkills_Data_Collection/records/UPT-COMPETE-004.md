# UPT-COMPETE-004 — Community Events (Events Page Carousel Section)

- **Product:** UpToSkills Student Application
- **Module:** Compete → Event Categories → Community Events
- **Page:** https://uptoskills.com/events
- **Evidence:** `evidence/UPT-COMPETE-004_community-events.png`
- **Status:** Screenshot UI documented; event-card workflows pending

## Navigation context
The user reports that selecting **Community Events** from the Compete menu automatically scrolls down to this section of the Events page. This is documented as a page section/anchor, not a confirmed separate route.

## Section heading and description
**Community Events**

“Discover events created by students, for their Communities. Join, learn, and network with peers.”

## Layout
A horizontally browsable event carousel is visible with three cards in the screenshot, previous/next arrow controls, and one highlighted pagination indicator followed by four inactive dot indicators. The exact total number of slides is not verified.

## Event card structure
Cards show varying combinations of:
- Event banner/image
- Registration status badge
- Event date and time
- Registration deadline where shown
- Share icon/action
- Event title
- Organizer name and logo
- Participation mode (Offline, Hybrid or Online)
- Capacity label (the visible examples show “Unlimited”)
- Register or Registration Closed button

## Screenshot examples (dynamic; not permanent knowledge)
| Event | Organizer | Status | Date/time shown | Register by | Mode | Capacity | Action |
|---|---|---|---|---|---|---|---|
| Ooty Hacks | HackHere | Registration Open | 18 Dec · 5:00 PM | 17 Dec · 7:31 PM | Offline | Unlimited | Register |
| Trivora | HackHere | Registration Open | 05 Dec · 9:00 AM | 04 Dec · 11:17 PM | Hybrid | Unlimited | Register |
| Orbix — 48-Hour Global Open ... | Makers Need More (MnM) | Registration Closed | 21 Nov · 12:00 AM | 23 Nov · 11:59 PM | Online | Unlimited | Registration Closed |

The event dates/deadlines are preserved as screenshot text only. They are not validated as current dates and must not be used as permanent RAG facts.

## Mobile app promotion
- **Heading:** Take your events everywhere
- **Description:** Download our mobile app to get instant alerts for new events, track registrations, and participate in hackathons on the go.
- **Visible elements:** QR code and Google Play badge.

The beginning of another teal/green section is visible below this promotion, but its heading and content are outside the screenshot.

## Dynamic-data policy
Do not store as permanent RAG facts: current event titles, banners, organizer names/logos, dates, registration deadlines, registration status, capacity/availability, carousel order or active slide. Use a refreshed events feed or authorized platform API for current values.

## Unknown behaviour to verify
1. Register workflow and authentication requirement.
2. Share icon behaviour.
3. Event card/title destination.
4. Carousel arrow behaviour and number of slides.
5. Whether pagination dots are clickable.
6. QR code and Google Play destination.
7. Content of the next section below the promotion.
8. Whether capacity can be a numeric limit rather than Unlimited.

## Notes
This record adds screenshot-level detail to the Community Events section already summarized in `UPT-COMPETE-002`. The event cards are examples from one captured state, not general policy.
