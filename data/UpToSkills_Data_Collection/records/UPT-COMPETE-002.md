# UPT-COMPETE-002 — All Events: Discover Opportunities

- **Product:** UpToSkills Student Application / Public Website
- **Navigation:** Compete → Event Categories → All Events
- **URL:** https://uptoskills.com/events
- **Inspection date:** 28 November 2026
- **Evidence basis:** Public page text/content inspection. Interactive clicks were not executed.
- **Status:** Page structure documented; event detail, registration, hosting, voting and filters/search workflows pending.

## 1. Hero / page introduction

**Heading:** Discover Opportunities

**Description:** Turn every opportunity into a chance to learn, showcase, and succeed. Explore global competitions and showcase your skills.

**Actions:** `Find Competitions`; `Host Opportunity`.

A banner/slide carousel area is present. The page extraction exposes repeated slide image references, but the exact slide count and transitions are not verified.

## 2. Event category labels

- Hackathon
- Cultural
- Hiring Challenge
- Community Event

The public extraction does not establish whether these are clickable filters or visual category labels.

## 3. Latest Competitions

Event cards expose a combination of: event image/banner, organizer logo, event title, organizer name, event mode (such as Online or In-Person), event category (such as Hackathon), registration state (such as Registration Open/Closed), event date, and a call to action (such as Register Now or Registration Closed).

Section action: `Explore All Competitions`. A horizontal swipe/scroll cue is present in the extracted content.

## 4. Events Available for Voting

**Description:** Vote for your favourite Idea Submissions in Competitions.

Cards expose event image, voting state (for example, voting upcoming or ended), date, event title, organizer, mode, category and actions such as `View Event` or `View Results`.

Section action: `View All Voting Competitions`. A horizontal swipe/scroll cue is present.

## 5. Community Events

**Description:** Discover events created by students, for their Communities. Join, learn, and network with peers.

Cards expose a combination of event image, registration state, date/time, registration deadline, event title, organizer/host, mode (online/offline/hybrid), capacity or registered/total count when present, and an action such as `Register` or `Registration Closed`. Cards are horizontally browsable.

## 6. Mobile application promotion

**Heading:** Take your events everywhere.

The page encourages downloading the mobile app for instant alerts about new events, registration tracking and participating in hackathons on the go.

## 7. Future Innovators / corporate and institutional section

**Heading:** Build your brand with Future Innovators.

The section describes strategic outreach and innovation-driven programs and shows marketing statistics: 350K+ Fresher Students, 8k+ Colleges & Universities and 2300+ Corporates. These are time-sensitive marketing claims, not permanent knowledge facts.

Actions: `Request Demo`, `How it Works`.

Audience blocks:
- **For Students:** Participate in hackathons, showcase skills to top companies, win prizes and build your portfolio. Action: `Learn More`.
- **For Colleges:** Host engaging campus events, attract industry partnerships and enhance student placement rates. Action: `Learn More`.
- **For Companies:** Discover top talent early, host recruitment challenges and build your employer brand. Action: `Learn More`.

## 8. Footer navigation observed

- **Our Products:** For Colleges, For Companies, AI Interview, AI Assessment, AI Resume Builder, Campus Collaboration, Hire Better with Us, College Services, Partner With Us, Thrill.
- **Jobs & Internships:** Jobs, Internships, IT & CS Jobs, Technical Jobs, Sales & Marketing Jobs, Banking & E-Com Jobs, Job Fairs, Intern with Uptoskills, Recruit us.
- **Leagues and Events:** My Leagues, Arena, Hall of Fame, Subscription, Pro Rewards, Community, Events, Hackathons, Awards.
- **Discover:** Blogs, Blog Shorts, RSS Feed, Support, Guides & FAQ, Privacy Policy, Terms & Conditions, Shipping Policy, Cancellation Policy.

The footer also shows contact information, social links, a site version label, safety label and a Dark Mode button. Exact link destinations and interaction behaviour are not tested here.

## 9. Search and filters — inspection note

No dedicated search field or filter panel was exposed in the public page content retrieved for this record. This does not prove that the fully rendered browser UI has no such controls. Confirm with screenshots if the user sees search/filter controls.

## 10. Dynamic content policy

Do not store these as permanent RAG facts: current event listings/titles, organizer names and live event descriptions, registration status, event dates/times/deadlines, capacity and registration counts, voting windows/status, and platform marketing statistics. Use a refreshed event feed or authorized API for current values.

## 11. Unknowns requiring screenshot or interaction evidence

1. `Find Competitions` destination/scroll behaviour.
2. `Host Opportunity` destination and event-host submission workflow.
3. Whether category labels are interactive filters.
4. Whether rendered UI contains search/filter controls not exposed by text extraction.
5. `Explore All Competitions` destination and pagination/list behaviour.
6. Event card click destination and event detail structure.
7. Registration workflow, eligibility, fields, validations and confirmation.
8. Voting eligibility, submission flow and restrictions.
9. `View Event` and `View Results` destinations.
10. Community event hosting workflow.
11. Mobile app destination and tracking details.
12. `Request Demo`, `How it Works` and `Learn More` destinations.

## 12. Related record

`UPT-COMPETE-001` documents the Compete mega-menu. This record documents the All Events destination page.

## Detailed update — Events Available for Voting (28 November 2026)

Description: “Vote for your favourite Idea Submissions in Competitions”. The section is displayed as a horizontally browsable carousel, with a `Swipe to scroll` cue and a `View All Voting Competitions` section action.

Observed card fields: event banner/image, voting state (for example, “Voting in [countdown]” or “Voting Ended”), displayed date, organizer logo/name, event title, mode, category, and an action such as `View Event` or `View Results`.

Public snapshot examples on 28 November 2026:

| Event | Organizer | Mode / category | Displayed state | Displayed date | Action |
|---|---|---|---|---|---|
| UptoSkills Reel Wars | Uptoskills | Online / Hackathon | Voting in 74d | 11 Feb | View Event |
| Startupthon | Podar College | Online / Hackathon | Voting Ended | 14 Sep | View Results |
| Rv College Startupthon | UptoSkills | Online / Hackathon | Voting Ended | 19 May | View Results |
| Startupthon 3.0 | Uptoskills | Online / Hackathon | Voting Ended | 16 Mar | View Results |

These names, states, countdowns, dates and carousel order are a snapshot only, not permanent RAG facts. The displayed card dates do not specify a year. Repeated DOM/card appearances are not evidence of duplicate event records.

Unknowns: `View All Voting Competitions` destination, upcoming `View Event` behaviour, `View Results` content, voting eligibility, vote limits, submission and anti-abuse rules.
