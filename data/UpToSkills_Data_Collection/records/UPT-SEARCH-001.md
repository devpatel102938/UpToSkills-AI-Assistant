# UPT-SEARCH-001: Global Search Overlay — Homepage Search

## Product
UpToSkills Student Application / Public Website

## Module
Home → Global Search

## Source
- Homepage: https://uptoskills.com/
- Evidence: `image(20261128-143124).png`
- Evidence date: 28 November 2026

## Purpose
A global search overlay opened from the search icon in the top-right area of the homepage header. It is intended to help visitors search across multiple UpToSkills content types.

## Entry point
Clicking the search icon in the homepage header opens the search panel over the homepage.

## Search input
Visible placeholder:

`Search jobs, internships, companies, events, colleges, profiles, leagues...`

## Search filters
A `Filter by:` label appears above the following filter chips:

1. All (selected in the screenshot)
2. Jobs
3. Internships
4. Companies
5. Events
6. Colleges
7. Profiles
8. Leagues
9. Pages

## Initial empty state
Heading: `Start typing to search`

Supporting text:

`Search for jobs, internships, companies, events, colleges, profiles, leagues, and pages`

The screenshot shows an empty search field and no results. This is recorded as the initial state, not as an error or a no-results response.

## Homepage content visible behind the overlay
The screenshot also shows:
- UpToSkills logo.
- Search icon.
- Messages icon.
- Notifications icon.
- Profile avatar.
- Hero text: `Connecting Colleges, Candidates, and Corporates through an Innovative Tech Platform`.
- Hero actions: `Visit Dashboard`, `Contact Us`.
- UpToSkills Pro promotional card with `AI Mock Interviews`, `Verified Assessments`, `₹10,000 Rewards`, and `Explore Pro`.
- `Latest Jobs & Internships` section with `View All`.
- Bottom navigation: Home, Jobs, Leagues, Compete, Discover, Enterprise.

These are cross-references to the existing homepage, navigation and Pro records; this record focuses on the global-search overlay.

## Dynamic content policy
Search results are dynamic. The assistant should query current search results rather than treating any result list as permanent RAG knowledge.

## Unknown behaviour requiring verification
- Search matching rules (exact, partial, phrase).
- Whether autocomplete or suggestions appear while typing.
- How selecting each filter changes results.
- Whether filters can be combined.
- Result-card layout for each content type.
- What happens when a result is selected.
- Loading, no-results and error states.
- Recent-search behaviour, if any.
- Whether authentication is required for some results.
- Closing behaviour (search icon, outside click, Escape, or another control).

## Privacy boundary
The screenshot includes a profile avatar, but no personal profile information is collected or stored.

## Collection status
Initial overlay structure documented from screenshot. Search execution and result navigation remain unverified.
