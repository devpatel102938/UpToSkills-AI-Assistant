# Collection Status

## Current release — v0.4.0 (29 November 2026)

- UpToSkills Student Application: **51 structured records**.
- InternOps Portal: **17 structured records**.
- Total: **68 structured records**.
- The structured source of truth is `uptoskills_collection.json`; `student_dashboard_navigation` maps student-app routes and `internops_navigation` separately maps authenticated InternOps routes and aliases.
- Authenticated routes are not automatically treated as verified UI: use each record's access note and unknowns before describing controls or workflows.
- The student-dashboard navigation map remains in the v0.3.0 history below. The new InternOps inventory, route map, alias rules and inspection boundaries are in **InternOps authenticated workspace integration — v0.4.0** at the end of this file.

---


## UpToSkills Student Application

| Record ID | Module | Evidence basis | Status |
|---|---|---|---|
| UPT-HOME-001 | Public homepage and global navigation | User screenshots | Header, hero, sidebar and six bottom-navigation labels documented; individual destinations tracked separately |
| UPT-SEARCH-001 | Global Search Overlay | User screenshot (homepage search icon) | Search field, nine content-type filters and initial empty state documented; query results and filter behaviour pending |
| UPT-NOTIFICATIONS-001 | Homepage Notifications Panel | User-shared screenshot and homepage header context | Notification feature opened and identified; detailed panel controls, categories and states require exact transcription/verification |
| UPT-ENTERPRISE-001 | Enterprise Solutions — For Colleges / For Corporates | User screenshot | Visible panel and service labels documented; Explore destinations pending |
| UPT-LEAGUES-001 | Explore All Leagues | Public page inspection recorded in conversation | Public overview documented; individual league workflows pending |
| UPT-ARENA-001 | Arena | Public page inspection recorded in conversation | Public overview documented; coding/submission workflows pending |
| UPT-LEAGUES-002 | Global Hall of Fame | Public page inspection recorded in conversation | Public overview documented; ranking/reward interactions pending |
| UPT-LEAGUES-003 | Elite Pro Rewards & Leaderboard | Public page inspection recorded in conversation | Public overview documented; claim/archive workflows pending |
| UPT-COMMUNITY-001 | Global Community | Public page inspection recorded in conversation | Public overview documented; post/reply workflows pending |
| UPT-JOBS-001 | Jobs & Internships mega-menu | User screenshot | Visible menu documented; destinations pending |
| UPT-JOBFLOW-001 | Jobflow — All / Jobs / Interns | Public page inspection and user screenshots | Shared Jobflow structure and Interns tab documented; interactive filters/application workflows pending |
| UPT-STUDENT-INTERNSHIPS-001 | Student Dashboard → My Internships | User URL + redacted user screenshot; unauthenticated route retrieval | Search and Company / Location / Application Status filters, card layout and progress-indicator presence documented; interactions pending |
| UPT-AI-INTERVIEW-001 | AI Interview | Public page inspection | Public page documented; interactive setup, proctoring and report workflows pending |
| UPT-AI-ASSESSMENT-001 | AI Assessment — Student Dashboard route | User-provided URL and navigation context | Route identified as second AI Solutions feature after AI Interview; generic page structure awaits screenshots |

## Job categories clarification
The four Job Categories entries (IT & CS Jobs, Technical Jobs, Sales & Marketing Jobs, Banking & E-Com Jobs) were confirmed by the user to show the same general Jobflow-style listing/detail structure. Do not duplicate the full Jobflow description for each category. Record category-specific differences only if evidence demonstrates them.

## Jobflow — Interns tab update
The user supplied two screenshots showing the Interns tab selected. Recorded: All/Jobs/Interns tabs; Experience (Any exp.), Date Posted (Any time), Sort by (Created At), On-site/Remote/Hybrid filters, More button with badge 1, Clear All (1), Search jobs, All Jobs and Applied Jobs listing tabs, internship cards, selected-internship detail panel, and Load More after scrolling. The More button opens an additional filter panel, but the exact extra-filter options still need transcription/verification.

Internship titles, companies, locations, compensation, deadlines, relative posting times and application statuses visible in examples are dynamic listing data and are not permanent RAG knowledge.

## Historical checkpoint from an earlier collection version
At this earlier checkpoint, the Internship Programs mega-menu was still pending. Under AI Solutions & JobFairs, AI Interview is publicly documented and the AI Assessment route is identified as the second feature. The authenticated AI Assessment page structure remains pending screenshots; Job Fairs remains to be examined. Record only internship-specific differences from the shared Jobflow page unless distinct workflows are observed.


## AI Interview page update
The public AI Interview page was inspected on 28 November 2026. Recorded: first practice session advertised as free; after that one credit covers one interview or test; Pro subscription includes 5 starting credits; 15 languages; 150+ companies; setup by company, pasted job ad, or manual skills/experience/language/question-count configuration; four-step flow (set round, overview/checks/rules, live interview, report); advertised face/gaze, fullscreen/tab, clipboard and screen-share proctoring; trust-score report; silent banners; laptop camera and real-browser requirement; personal practice report described as private from colleges/recruiters. These are page claims, not independently tested behaviours. Current credits, company catalogue, sample package values and student reports are dynamic/private.

| UPT-AI-INTERVIEW-002 | Student Dashboard — AI Practice Interview Setup | User-provided URL; public request returned generic marketing content | Actual dashboard UI not exposed; awaiting screenshots; generic structure only, no personalized data |
| UPT-AI-INTERVIEW-003 | Student Dashboard — Get Credits / Buy Credits | User-provided URL; exact route returned generic marketing content; related subscription comparison inspected | Purchase UI not exposed; awaiting screenshots; related public plan pricing separately attributed |

| UPT-JOB-FAIRS-001 | Discover Job Fairs | Public page inspection (28 Nov 2026) | Page structure documented; filters, event detail and registration workflows pending |

| UPT-COMPETE-001 | Compete mega-menu — Event Categories and Support & Resources | User screenshot | Visible menu and labels documented; linked program pages/workflows pending |
| UPT-COMPETE-002 | All Events — Discover Opportunities | Public page inspection (28 Nov 2026) | Page structure documented: hero, categories, Latest Competitions, Voting Events, Community Events, mobile-app promotion, Future Innovators and footer; dynamic event data and workflows pending |
| UPT-COMPETE-003 | Hackathons | Public page inspection | Public listing and sample event-detail structure documented; interactions pending |

## Global Community navigation deduplication
The `Global Community` entry under `Compete > Support & Resources` was confirmed by the user to open the same page already documented as `UPT-COMMUNITY-001` (`https://uptoskills.com/leagues/community`). It is an additional navigation entry point, not a separate feature. Reuse `UPT-COMMUNITY-001` and do not create duplicate RAG documents.

## InternOps Portal — v0.3.0 historical baseline
At v0.3.0, InternOps contained only the public portal-shell record `INTERNOPS-PORTAL-001`; its authenticated interface had not yet been inspected. The v0.4.0 expansion below supersedes that baseline with screenshot-grounded authenticated records.

## Collection rules
1. Maintain separate product scopes for UpToSkills Student Application and InternOps.
2. Assign unique IDs to modules/features.
3. Keep source URL or screenshot evidence references on every record.
4. Separate verified observations, user-reported interactions, inferences and unknowns.
5. Mark live listings, rankings, deadlines, counters, user-specific data and community content as dynamic.
6. Do not claim an interaction works based only on a screenshot or button label.
7. Keep structured JSON as the source of truth; generate RAG-ready Markdown after review.
8. Keep the shared Jobflow structure in one record; document tab/category-specific differences as extensions.


## AI Interview student-dashboard route update
The user supplied `https://uptoskills.com/student-dashboard/ai-practice/interview`, described as the page reached after selecting “Start Your Free Interview.” Public inspection did not expose the authenticated dashboard UI; only generic marketing content was returned. Await screenshots to document generic sections, controls, configuration options, instructions, permissions, validation, and workflow. Exclude names, email, IDs, profile details, personal interview history, scores, and reports. Do not request credentials.


## AI Interview — Get Credits route update
The user reports that `https://uptoskills.com/student-dashboard/ai-practice/buy-credits` opens after selecting Get Credits. Public inspection of this exact route returned generic marketing/footer content, not the purchase interface. A separate public subscription page (`https://uptoskills.com/subscription`) showed Extra Credits Purchase as unavailable for Rookie and ₹29 each + stackable discounts for Pro in its comparison table (inspected 28 November 2026). This is related pricing-page information, not confirmation of the exact buy-credits screen. Credit pack options, checkout, payment states, expiry and eligibility require user screenshots. Exclude student-specific balance, transaction and payment details.


## AI Assessment route update
The user identified `https://uptoskills.com/student-dashboard/ai-practice/assessment` as the AI Assessment route, reached by scrolling the AI Interview/practice page to an AI test entry and selecting Open. Mark this route as identified and classify it as the second feature under AI Solutions & JobFairs, separate from AI Interview. The public request did not expose the authenticated assessment UI; request screenshots for generic page structure and workflow only. Exclude names, account details, personal attempts, answers and scores.


## Job Fairs page update
The public page `https://uptoskills.com/job-fairs` was inspected. Recorded: Discover Job Fairs heading and introduction; search field placeholder “Search job fairs by title, industry, or location...”; Filters control; Upcoming Job Fairs carousel; example card PODAR Internship cum Job Fest 2.0 with Upcoming badge, countdown snapshot 0d 0h 0m, registration deadline display “May 25”, offline mode, IT & Software industry and View Details; Success Stories section (individual testimonial identities/content not retained); Why Attend Job Fairs benefits (Meet Recruiters, Multiple Opportunities, Instant Feedback); closing CTA Browse All Fairs and Learn More; general footer sections. The event countdown/deadline may be stale or inconsistent with inspection date and must not be reused as current information. Filters options, View Details, registration and CTA workflows require screenshots/interaction evidence.


## Compete mega-menu update
The user provided a screenshot of the expanded Compete navigation. Recorded two columns: Event Categories (All Events, Hackathons, Community Events, Startupthon, Voting Events, Awards) and Support & Resources (FAQ, Guides, Thrill, Event Communities, Global Community). Descriptions are recorded only as visibly shown; some are truncated. All destination pages, nested menus and program workflows are pending user-provided URLs/screenshots. Do not duplicate Global Community until its destination is confirmed against UPT-COMMUNITY-001.


## All Events page update — UPT-COMPETE-002
The public page `https://uptoskills.com/events` was inspected on 28 November 2026. Recorded sections: Discover Opportunities hero with `Find Competitions` and `Host Opportunity`; event category labels Hackathon, Cultural, Hiring Challenge and Community Event; Latest Competitions cards and `Explore All Competitions`; Events Available for Voting with `View Event`, `View Results` and `View All Voting Competitions`; Community Events; mobile-app promotion; Future Innovators section for Students, Colleges and Companies; and footer navigation groups. Cards expose varying combinations of title, organizer, event mode, category, date/time, registration deadline, capacity/count, registration/voting state and action. No dedicated search field or filter panel was exposed in the retrieved public page text; this remains unconfirmed for the fully rendered browser UI. Current event names, organizers, deadlines, registration/voting statuses, counts and marketing statistics are dynamic and must not be treated as permanent RAG facts. Hosting, registration, voting and event detail workflows require interaction evidence.


## Hackathons page update — UPT-COMPETE-003
Public page `https://uptoskills.com/hackathons` inspected on 28 November 2026. Recorded search input, long event-card listing, card information fields, and one sample event-detail layout with About, Challenges, Prizes, FAQs and Certificate tabs. Sample challenge stages: Problem & Innovation, Build & Implement, Demonstration & Impact. Additional event detail fields include registration deadline, location/link, fee, organiser contact, eligibility, participant limit, certificate and mobile-app QR promotion. Current event data is dynamic. Search, See More, expand, registration, team, submission and certificate workflows remain pending. A separate help guide mentions a Timeline section, but it was not visible among the sample event tabs; do not generalize.

| UPT-COMPETE-004 | Community Events carousel section on Events page | User screenshot and reported auto-scroll from Compete menu | Visible structure documented; registration, share, card navigation and carousel interactions pending |


## Community Events carousel update — UPT-COMPETE-004
The user shared a screenshot reached after selecting Compete > Event Categories > Community Events. The action auto-scrolls the Events page to a `Community Events` section. Recorded description, horizontally browsable three-card screenshot state, previous/next arrows, pagination indicators, event card fields, screenshot examples (Ooty Hacks, Trivora, Orbix), and the mobile-app QR/Google Play promotion. Current card names, organizers, dates, deadlines, registration states, capacity, and carousel order are dynamic and not permanent RAG knowledge. Register, share, event-card navigation, carousel controls and QR destinations remain unverified. See `records/UPT-COMPETE-004.md`.


## Startupthon and voting events update (28 November 2026)

| Record ID | Module | Evidence basis | Status |
|---|---|---|---|
| UPT-COMPETE-005 | Startupthon promotional landing page | Public page inspection: https://uptoskills.com/startupthon | Page sections documented; campaign-specific values and View Event Details route/version require cross-check |
| UPT-COMPETE-006 | Startupthon 3.0 event details | Public page inspection: https://uptoskills.com/events/55961477; user-reported navigation from View Event Details | Tabs, voting panel, challenges, timeline, prizes, FAQ topics, eligibility and community panel documented; interactions pending |

### Voting section added to UPT-COMPETE-002
The All Events record now contains the detailed `Events Available for Voting` section: description, horizontal carousel, card fields, `View Event` / `View Results`, and `View All Voting Competitions`. A 28 November 2026 snapshot showed UptoSkills Reel Wars (voting countdown) plus Startupthon, RV College Startupthon and Startupthon 3.0 entries marked Voting Ended. The names, displayed dates, countdown and voting states are dynamic and must not be used as current values without refreshing.

### Startupthon version discrepancy
The `/startupthon` landing page says **STARTUPTHON 2.0**, while the reported `View Event Details` destination `/events/55961477` says **Startupthon 3.0**. Both are preserved as distinct records with an explicit discrepancy note. Do not silently merge them or assume they are the same edition.

The Startupthon 3.0 event page lists schedule windows between November 2025 and April 2026. These dates are historical as of 28 November 2026; the event page also says Registration Closed and Voting has ended. Keep them as this specific event's historical details, not upcoming dates.


## Startupthon and voting events update (28 November 2026)

| Record ID | Module | Evidence basis | Status |
|---|---|---|---|
| UPT-COMPETE-005 | Startupthon promotional landing page | Public page inspection: https://uptoskills.com/startupthon | Page sections documented; campaign-specific values and View Event Details route/version require cross-check |
| UPT-COMPETE-006 | Startupthon 3.0 event details | Public page inspection: https://uptoskills.com/events/55961477; user-reported navigation from View Event Details | Tabs, voting panel, challenges, timeline, prizes, FAQ topics, eligibility and community panel documented; interactions pending |

### Voting section added to UPT-COMPETE-002
The All Events record now contains the detailed `Events Available for Voting` section: description, horizontal carousel, card fields, `View Event` / `View Results`, and `View All Voting Competitions`. A 28 November 2026 snapshot showed UptoSkills Reel Wars (voting countdown) plus Startupthon, RV College Startupthon and Startupthon 3.0 entries marked Voting Ended. The names, displayed dates, countdown and voting states are dynamic and must not be used as current values without refreshing.

### Startupthon version discrepancy
The `/startupthon` landing page says **STARTUPTHON 2.0**, while the reported `View Event Details` destination `/events/55961477` says **Startupthon 3.0**. Both are preserved as distinct records with an explicit discrepancy note. Do not silently merge them or assume they are the same edition.

The Startupthon 3.0 event page lists schedule windows between November 2025 and April 2026. These dates are historical as of 28 November 2026; the event page also says Registration Closed and Voting has ended. Keep them as this specific event's historical details, not upcoming dates.


## Latest addition — UPT-COMPETE-007: Excellence Awards

Public page inspected: https://uptoskills.com/awards (28 November 2026). Recorded the “The 24th Annual Excellence Awards” hero, page description, View Awards and Past Winners actions, Award Categories section, visible “All” control, and the current inspection response “No awards found”. This is a partial page-shell observation only: the response does not prove that fully rendered awards data is absent. Award category names, nomination criteria, winner records, prizes, past-winner archive and click workflows remain unverified and must not be invented. See `records/UPT-COMPETE-007.md`.


## Latest addition — UPT-SUPPORT-FAQ-001: Frequently Asked Questions

Public page inspected: https://uptoskills.com/help/faqs (28 November 2026). The page reports 221 answers, showing entries 1–15 on the first page. Recorded search input, category counts (All 221; Getting Started 10; For Students 36; HR's/Corporates 68; Faculty/College 46; Common Guides 28; Freshers 33), pagination (Previous, 1, 2, …, 15, Next), Ask Skillo assistant and full-guides link. The first page contains 15 student-tagged Q&As on AI Interview/Assessment XP, Arena rewards and features, Aura, Arena SQL and code execution, missed challenges, Aura Shop, resume-builder AI failure and resume limits/template switching. Concise summaries are in `records/UPT-SUPPORT-FAQ-001.md`. Only 15 of 221 were accessible in this inspection; remaining pages and category filters still require browser interaction/screenshots. The linked Guides index (`https://uptoskills.com/help/guides`) separately reports 82 guides and its own category counts; do not merge it into the FAQ total. Published rules/limits and rewards may change; re-verify before treating as current.


## Latest addition — UPT-SUPPORT-GUIDES-001: For Students help category

Public page inspected: https://uptoskills.com/help/category/10 (28 November 2026). This is the For Students help category landing page, not an individual article. It lists 32 student guides and 14 category FAQs. Guide titles and topic coverage are catalogued in `records/UPT-SUPPORT-GUIDES-001.md`; individual guide article bodies have not yet been inspected. Treat view counts/publication dates as snapshot metadata. Pricing, AI credits, XP/Aura rules and rewards in guide snippets may become stale. Flagged discrepancy: the UptoSkills Rewards Guide snippet says monthly rewards up to ₹1,500, while `UPT-LEAGUES-003` Pro Rewards page lists ₹5,000/₹3,000/₹2,000 for the monthly top three. Do not reconcile without source confirmation. Main FAQ index remains separately recorded as 221 answers; do not merge the 14 category FAQs into that count without checking whether they overlap.


## Latest additions — 28 November 2026 (version 0.2.2)

| Record ID | Module | Evidence basis | Status |
|---|---|---|---|
| UPT-THRILL-001 | Our Products → Thrill | Public URL inspection | Only title/tagline/logo exposed; rendered screenshot required for actual product structure |
| UPT-SUPPORT-002 | Support / Get in Touch | Public page inspection | Contact channels, visible form fields, quick-support cards and footer documented; interactions pending |
| UPT-STUDENT-COMPETITIONS-001 | Student Dashboard → Competitions | User URL + public route inspection | Authenticated UI not exposed; redacted screenshot required |

### Privacy note
For authenticated student pages, collect only generic interface structure and workflows. Do not retain individual student profile details, account identifiers, histories, scores or contact/payment data.


## Latest additions — 28 November 2026 (version 0.2.3)

| Record ID | Product | Module | Evidence basis | Status |
|---|---|---|---|---|
| UPT-DISCOVER-001 | UpToSkills Student Application | Discover → Intern with UptoSkills | User screenshot + public page inspection | Internship landing page structure documented; interactive application/search/filter flows pending |
| INTERNOPS-PORTAL-001 | InternOps Portal | Public portal entry point | Public landing-page portal link + direct portal root inspection | Portal identity and destination confirmed; authenticated dashboard not publicly exposed |

### Intern with UptoSkills / InternOps distinction
The Discover mega-menu item **Intern with Uptoskills** leads to `https://uptoskills.com/intern-with-uptoskills`, a public internship overview/recruitment landing page. That page separately shows **Already an intern? Go to the Intern Portal**, linking to `https://internops.uptoskills.com/`. The InternOps public shell identifies itself as **InternOps — Workforce & Operations Platform**, but authenticated modules remain uninspected.

The public internship page shows a 3–6 month, work-from-home, certified programme summary; benefits and internship-model explanation; an open-position search field; category filters (All, Business & Ops, Core & Emerging Tech, Data & AI, Design, Development, Marketing & Growth); 9 of 35 positions in the inspected snapshot; position cards with Apply Now/View Details; and Show more positions. Current position titles/counts and marketing metrics are dynamic and must not be stored as durable RAG facts.

### Privacy and verification
For InternOps authenticated screenshots, collect generic navigation, modules, controls and workflows only. Exclude names, email addresses, IDs, scores, private tasks, personal histories and payment/contact details.


## Discover → Learn & Support update — 28 November 2026 (version 0.2.4)

| Record ID | Module | Evidence | Status |
|---|---|---|---|
| UPT-DISCOVER-007 | Discover mega-menu / Learn & Support navigation | User screenshot + route descriptions | Menu columns and destinations catalogued; Guide/FAQ share `/help` by user report |
| UPT-DISCOVER-008 | Blogs | Public page inspection | Search, 17 categories, sort control, 103+ article count, Recent Articles, Featured and pagination documented; article bodies and interactions pending |
| UPT-DISCOVER-009 | Blog Shorts | Public page inspection | Video/image/poll feed types and sample post structure documented; social interactions untested |
| UPT-DISCOVER-010 | RSS Feed | Public route inspection | `/rss` returned HTML site shell, not an RSS/XML feed in inspection; endpoint unverified |
| UPT-SUPPORT-HUB-001 | Help Center hub | Public `/help` page inspection | Search, popular terms, categories, guide previews, FAQ previews, Ask Skillo, footer documented; controls untested |
| UPT-SUPPORT-002 | Support / Get in Touch | Public `/support` page inspection | Contact methods, required form fields, quick-support cards and footer documented; submission untested |

### Existing Discover records reconciled
`UPT-DISCOVER-002` Refer & Earn; `UPT-DISCOVER-003` Campus Ambassador; `UPT-DISCOVER-004` UptoSkills Pro; `UPT-DISCOVER-005` AI Resume Builder; `UPT-DISCOVER-006` Partner with UptoSkills were added to the master JSON from the earlier inspected page notes so they are represented in the source-of-truth database as well as the conversation record. `UPT-THRILL-001` and `UPT-STUDENT-COMPETITIONS-001` were also added to the JSON master from their existing Markdown records.

### Help Center count discrepancies
- `/help` and `/help/guides` report 92 total guides; the visible category guide counts sum to 91 (7+42+17+10+7+8).
- The prior `/help/category/10` page snapshot recorded 32 Student guides and 14 FAQs; current `/help` and `/help/guides` show 42 Student guides and 36 student answers. Keep both observations source-attributed pending confirmation.
- `/help` displays 221 answers and category answer counts that sum to 221. The dedicated `/help/faqs` page remains separately catalogued.

### Data freshness and quality
Blog titles, author/date, counts, featured ordering, Blog Shorts posts, polls and engagement values are dynamic. Support statistics are marketing snapshots. The `/rss` route did not return XML in this inspection; don't advertise it as a working RSS feed until verified in a normal browser or via a confirmed feed endpoint.


## Enterprise section — latest update (28 November 2026, v0.2.5)
- `UPT-ENTERPRISE-001`: Enterprise overlay screenshot documented.
- The panel is titled **Enterprise** and contains an **Enterprise Solutions** section.
- Two audience cards are visible: **For Colleges** and **For Corporates**.
- For Colleges shows Corporate Collaboration, AI Tools and FDP, plus Explore.
- For Corporates shows Talent Sourcing, AI Tools and Jobs and Competitions, plus Explore.
- Bottom navigation labels visible across the screenshot: Home, Jobs, Leagues, Compete, Discover and Enterprise. The Compete item is highlighted in this screenshot while the Enterprise panel is open.
- The six top-level navigation labels are now catalogued. This does not mean every page and workflow under all six areas has been fully inspected.
- Destination pages and interactions for all Enterprise service labels and Explore actions remain pending.


## Global Search — latest update (28 November 2026, v0.2.6)
- `UPT-SEARCH-001`: Global search overlay opened through the search icon in the homepage header.
- Search placeholder covers jobs, internships, companies, events, colleges, profiles, leagues and pages.
- Filter chips: All, Jobs, Internships, Companies, Events, Colleges, Profiles, Leagues and Pages.
- Initial empty state: “Start typing to search” with explanatory text.
- Screenshot evidence stored at `evidence/UPT-SEARCH-001_global-search-overlay.png`.
- Search results, autocomplete, filter behaviour and selected-result navigation remain unverified.


## Notifications — latest update (28 November 2026, v0.2.7)
- `UPT-NOTIFICATIONS-001`: Homepage notification panel, opened from the bell icon in the top-right header.
- Kept separate from the Messages panel.
- Scope is generic notification UI and workflows only. Do not collect individual student notification history or private contents.
- Detailed panel heading, categories, unread/read state, controls, selection behaviour and empty states remain to be transcribed/verified.
- Screenshot was shared in conversation but was not available as a standalone file to embed in the archive during this update.

## Student Account Menu — latest update (28 November 2026, v0.2.8)
- `UPT-ACCOUNT-MENU-001`: Profile-avatar dropdown documented from a user screenshot.
- Account header pattern: “Hey [display name]!” and “Student Account”.
- Menu actions, in order: Go to your dashboard, Profile, Settings, Light Mode and Logout.
- Logout is visually separated from the main menu actions.
- Personal display name and profile photo identity are excluded from shared knowledge.
- Destination routes, theme persistence, logout flow and menu dismissal behaviour remain unverified.
- Evidence screenshot stored at `evidence/UPT-ACCOUNT-MENU-001_profile-dropdown.png`.

## My Internships — authenticated dashboard update (v0.2.9)
- `UPT-STUDENT-INTERNSHIPS-001`: Student Dashboard → My Internships (`https://uptoskills.com/student-dashboard/internships`).
- The screenshot shows search by internship title/company/location (placeholder clipped), and dropdown filters for Company (`All Companies`), Location (`All Locations`) and Application Status (`All Statuses`).
- A card-style record area, a vertical ellipsis control and a compact progress/stage indicator are visible.
- Individual role, company, date, location, account details and per-application stage/status were excluded. The stored evidence screenshot masks personal and application-specific data.
- The unauthenticated route retrieval returned generic platform overview content rather than the authenticated dashboard. The supplied screenshot is the UI evidence.
- Search, filter, card, menu and stage workflows remain pending verification.

### Privacy rule for authenticated dashboard evidence
Retain only generic navigation, control labels, card schemas and workflow patterns. Do not store student names, email addresses, profile photos, account balances, profile-completion percentages, private application records or individual application statuses.

## Current collection counts (v0.2.9)
- UpToSkills Student Application: 41 structured records.
- InternOps Portal: 1 structured record.
- Total: 42 structured records.


## Student Dashboard navigation expansion — final integration (v0.3.0, 28 November 2026)

The user completed this collection pass to prepare grounded platform knowledge for an AI assessment assistant that can answer questions and navigate users to the right application feature.

| Record ID | Dashboard destination | Evidence basis | Status / boundary |
|---|---|---|---|
| UPT-STUDENT-DASHBOARD-001 | Student Dashboard sidebar navigation | User screenshot; redacted evidence | Menu labels recorded; known routes mapped; My Jobs destination remains unknown |
| UPT-STUDENT-INTERNSHIPS-001 | My Internships | Existing v0.2.9 screenshot record | Retained; connected to sidebar index; search/filter/card interactions remain pending |
| UPT-STUDENT-LEAGUES-001 | My Leagues | User-provided route and menu label | Distinct dashboard route; authenticated page body not exposed |
| UPT-STUDENT-EVENTS-001 | My Events | User-provided route and menu label | Distinct from public `/events`; page body not exposed |
| UPT-STUDENT-AURA-QUESTS-001 | Aura Rewards → Quests | User-provided route | Route identified; quest UI/progress/rewards not exposed |
| UPT-STUDENT-ACADEMICS-001 | Academics | User-provided route and menu label | Distinct from Help Center Academics guide; page body not exposed |
| UPT-STUDENT-CERTIFICATES-001 | My Certificate | User-provided route and menu label | Distinct from help articles and event certificate tabs; page body not exposed |
| UPT-STUDENT-AWARDS-001 | Awards | User-provided route and menu label | Distinct from public Excellence Awards and leaderboards; page body not exposed |
| UPT-STUDENT-SUBSCRIPTION-001 | Subscription | User-provided route and menu label | Distinct from public subscription comparison and Buy Credits; page body not exposed |
| UPT-STUDENT-REFER-EARN-001 | Refer & Earn | User-provided route and menu label | Distinct from public referral programme page; page body not exposed |
| UPT-STUDENT-ONBOARDING-001 | Onboarding | User-provided route; screenshot alongside URL only shows sidebar | Route identified; onboarding fields/steps/workflow not exposed |

### Confirmed feature deduplication and cross-reference rules
1. **AI Practice Hub** (`/student-dashboard/ai-practice`) is a parent navigation entry point to existing `UPT-AI-INTERVIEW-002`, `UPT-AI-INTERVIEW-003` and `UPT-AI-ASSESSMENT-001` records. It is not a separate feature record. The public AI Interview page `UPT-AI-INTERVIEW-001` remains related context.
2. **Arena** (`/student-dashboard/arena`) is an additional entry point to the existing `UPT-ARENA-001` feature, as confirmed by the user. No duplicate record was created.
3. **My Internships** continues to use `UPT-STUDENT-INTERNSHIPS-001`.
4. **My Leagues** remains separate from public Explore All Leagues (`UPT-LEAGUES-001`).
5. **My Events** remains separate from public All Events (`UPT-COMPETE-002`) and event-detail pages.
6. **Aura Rewards / Quests** is a separate authenticated route. Public league quest counts and Arena reward examples are related context, not personal quest state.
7. **Academics** remains separate from the Help Center guide catalogue (`UPT-SUPPORT-GUIDES-001`).
8. **My Certificate** remains separate from Help Center certificate guides/FAQs and event-specific Certificate tabs.
9. **Awards** remains separate from public Excellence Awards (`UPT-COMPETE-007`) and public leaderboards.
10. **Subscription** remains separate from the public plan comparison (`UPT-DISCOVER-004`) and Buy Credits (`UPT-AI-INTERVIEW-003`).
11. **Refer & Earn** remains separate from the public referral programme record (`UPT-DISCOVER-002`). Its advertised rewards are not the user's personal account earnings.
12. **Onboarding** is a user-provided route. The accompanying screenshot documents the sidebar only, not the onboarding screen.

### Authenticated-page evidence boundary
Public retrieval of the new dashboard routes returned generic UpToSkills marketing content rather than their authenticated page bodies. Except for the existing My Internships screenshot and the new redacted sidebar screenshot, page-specific controls and workflows are **not verified**. Route names alone are not enough to infer page contents. For these records, the assistant may provide the known route and explain that the page details have not been verified.

### Privacy handling
The newly archived sidebar screenshot masks the profile block. Do not retain student names, emails, avatars, profile-completion percentages, account balances, referral codes, invited-person identities, private application histories, individual scores, or account-specific quest/event/certificate/subscription states.

### Structured navigation map
The source-of-truth JSON contains `student_dashboard_navigation`, linking each visible side-menu item to its known route and record. It identifies parent hubs and same-feature entry points separately from distinct dashboard pages. My Jobs is shown in the screenshot but has no collected route in this pass.

### Historical inventory at v0.3.0 (28 November 2026)
- UpToSkills Student Application: 51 structured records.
- InternOps Portal: 1 structured record.
- Total: 52 structured records.

---

## InternOps authenticated workspace integration — v0.4.0 (29 November 2026)

The user completed a screenshot-led inspection pass of the authenticated InternOps workspace. The v0.3.0 Student Application records are retained; new InternOps data is stored under the separate `INTERNOPS-PORTAL` product.

### InternOps inventory

| Record ID | Page / feature | Route | Evidence and coverage |
|---|---|---|---|
| INTERNOPS-PORTAL-001 | Public entry and authenticated workspace overview | `https://internops.uptoskills.com/` | Public identity and entry flow linked from `UPT-DISCOVER-001`; dashboard entry confirmed by user |
| INTERNOPS-DASHBOARD-001 | Intern Dashboard | `/dashboard` | Dashboard layout, sidebar, shared Skill Leagues panel, summary cards, attendance summary, quick actions |
| INTERNOPS-TASKS-001 | Tasks | `/tasks` | Task Workspace, Daily Activity and Task History subtabs documented |
| INTERNOPS-COMPLETION-FORM-001 | Completion Form | `/completion-feedback` | Locked state and Back to dashboard destination documented; actual form unavailable in captured state |
| INTERNOPS-SOCIAL-FEED-001 | Feed & Discovery | `/social/feed` | Route and sidebar hierarchy documented; page body not captured |
| INTERNOPS-SOCIAL-COMMUNITIES-001 | Communities | Direct route not supplied | Sidebar and Feed & Discovery entry points confirmed as the same feature; page body not captured |
| INTERNOPS-SOCIAL-INSIGHTS-001 | Insights | `/social/insights` | Sidebar and Feed & Discovery entry points confirmed as the same feature; page body not captured |
| INTERNOPS-MEETINGS-001 | Meetings | `/meetings` | Search, status/date filters, view controls and table schema documented |
| INTERNOPS-ATTENDANCE-001 | My Attendance | `/attendance` | Sidebar location and route identified; dedicated page body not captured |
| INTERNOPS-RATINGS-001 | My Ratings | `/ratings` | Summary cards, Detailed Reviews, Weekly Scorecard and Dashboard metric relationship documented |
| INTERNOPS-REQUESTS-001 | My Requests / Portal Requests | Route not supplied | Summary cards, search/status controls, Mine Only, empty state and New Request entry documented |
| INTERNOPS-REQUEST-CREATION-001 | Create New Request form | Modal from Portal Requests | Fields, optional attachments, required declaration and visible actions documented |
| INTERNOPS-NOTICE-BOARD-001 | Notice Board | `/notices` | Notice categories, search and empty state documented |
| INTERNOPS-CERTIFICATES-001 | My Certificates | `/my-certificates` | Read-only statement and empty state documented |
| INTERNOPS-NOTIFICATIONS-001 | Notifications | `/notifications` | All/Unread/Read format, bulk actions, card schema and generic message templates documented |
| INTERNOPS-PROFILE-001 | Profile | `/profile` | Profile field schema, first/last-name edit area and Active Sessions entry documented |
| INTERNOPS-SESSIONS-001 | Active Sessions | `/sessions` | Summary cards, device-session card schema, bulk and individual revoke controls identified; actions not tested |

### Confirmed navigation relationships and deduplication
1. The public internship landing page `UPT-DISCOVER-001` (`https://uptoskills.com/intern-with-uptoskills`) exposes the **Already an intern? Go to the Intern Portal** link to `https://internops.uptoskills.com/`. This opens the separate InternOps product. Do not merge InternOps into the Student Application.
2. The public internship landing page and main UpToSkills homepage share the bottom navigation labels **Home, Jobs, Leagues, Compete, Discover, Enterprise**. The user confirmed that selecting Home from the internship page opens `https://uptoskills.com/`. These are public website navigation items, not InternOps sidebar modules.
3. Social Network → Communities and Feed & Discovery → Communities are two entry points to the same feature. Use `INTERNOPS-SOCIAL-COMMUNITIES-001` once.
4. Social Network → Insights and Feed & Discovery → Insights are two entry points to the same feature. Use `INTERNOPS-SOCIAL-INSIGHTS-001` once.
5. Profile → Active Sessions → Review and Personal → Sessions open the same Sessions page. Use `INTERNOPS-SESSIONS-001` once.
6. Dashboard Quick Actions link Daily activity and My tasks to `INTERNOPS-TASKS-001`, My attendance to `INTERNOPS-ATTENDANCE-001`, My ratings to `INTERNOPS-RATINGS-001`, and My profile to `INTERNOPS-PROFILE-001`.
7. The Dashboard's average-rating and total-ratings summary metrics correspond to My Ratings' Average Score and Total Reviews summary fields. Dashboard is the summary view; My Ratings contains detailed reviews and a weekly scorecard.
8. The **Skill Leagues** panel appears on Dashboard, Completion Form, Meetings, Notice Board and My Certificates. Document it as one shared component, not as five separate page-specific catalogues.
9. New Request on Portal Requests opens the Create New Request modal. Keep list management (`INTERNOPS-REQUESTS-001`) and form schema (`INTERNOPS-REQUEST-CREATION-001`) related but distinct.

### Page-body limitations
The following features are route- or navigation-identified but their authenticated page body was not supplied in screenshots: Feed & Discovery, Communities, Insights and My Attendance. The People sidebar item is expandable, but its child links were not captured. No page controls, metrics or workflows are inferred for those areas.

### Interaction verification boundary
Screenshot visibility does not prove that an action works. Buttons and controls are documented as visible/labelled unless a specific destination was confirmed by the user. Examples of confirmed destinations include Completion Form → Back to dashboard, Profile → Active Sessions → Review, and the shared navigation aliases listed above. Request submission, task submission, meeting joining, request approval, notification deletion/mark-read, profile save and session revocation were not executed/tested in this collection pass.

### Privacy and evidence handling
- The authenticated screenshots contained personal identifiers, profile details, account-specific counts, private task/activity examples, meeting information, review names/scores/remarks, notification records/user IDs, and session timestamps.
- Raw InternOps screenshots are deliberately **not copied into the final evidence folder**. The structured observations and Markdown records retain generic UI labels, field schemas, navigation and workflow patterns only.
- Do not retain names, emails, intern codes, private tasks/submissions, meeting participants, individual attendance history, personal ratings/remarks, request text, certificates, notification histories, device identifiers, IP addresses or session timestamps.
- Dynamic values such as counters, counts, ratings, dates, time windows, track availability and session state must not be used as durable RAG facts.

### Inventory at v0.4.0
- UpToSkills Student Application / Public Website: **51 structured records**.
- InternOps Portal: **17 structured records** (including the updated portal overview).
- Total: **68 structured records**.

