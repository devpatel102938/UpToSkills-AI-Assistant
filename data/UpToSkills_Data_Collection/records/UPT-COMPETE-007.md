# UPT-COMPETE-007: Excellence Awards

- **Product:** UpToSkills Student Application / Public Website
- **Module:** Compete → Event Categories → Awards
- **Source:** https://uptoskills.com/awards
- **Checked:** 28 November 2026
- **Status:** Public page shell documented; awards content and interactions require screenshot/browser verification.

## Observed page structure

### Hero
- Eyebrow: “The 24th Annual”
- Heading: “Excellence Awards”
- Description: “Celebrating the visionaries, innovators, and leaders shaping the future of our industry.”
- Actions: **View Awards** and **Past Winners**.

### Award Categories
- Heading: “Award Categories”
- Description: “Honoring outstanding achievements across distinct categories.”
- Visible category/filter control: **All**.
- Result state in the inspected page response: **No awards found**.

### Footer / global elements returned by the page
- Social links: LinkedIn, X (Twitter), Facebook, Instagram, YouTube.
- Footer groups: Our Products; Jobs & Internships; Leagues and Events; Discover; Contact Info.
- Displayed contact location: Palam, New Delhi.
- Displayed contact phone: +91-9319772294.
- Displayed version: v1.43.5.
- Dark Mode control visible.

## Verification notes

The public page inspection returned the page shell and a “No awards found” state. This does **not** prove that the rendered page has no award data; award content may be dynamically loaded or require a fully rendered browser session. No award category names, winners, nominees, eligibility criteria, prize details, or nomination workflows are inferred.

## Unknowns requiring screenshot or interaction evidence
1. Destination and behaviour of **View Awards**.
2. Destination and behaviour of **Past Winners**.
3. Whether **All** is a filter and what other categories exist.
4. Award categories, eligibility and nomination criteria.
5. Award submission/nomination workflow.
6. Individual award detail layout.
7. Past-winner archive structure.
8. Authentication requirements.

## RAG handling

Treat stable navigation and page-purpose information as candidate shared knowledge only after verification. Award lists, winners, nomination windows, results, dates and any counters are potentially changing information and should be refreshed rather than stored as permanent facts.
