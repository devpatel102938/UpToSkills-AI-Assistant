# UPT-STUDENT-SUBSCRIPTION-001 — Student Dashboard: Subscription

## Product and navigation
- Product: UpToSkills Student Application
- Path: Student Dashboard → Side Menu → Subscription
- URL: https://uptoskills.com/student-dashboard/subscription

## Verified information
- The user supplied this route as the Student Dashboard **Subscription** page.
- Unauthenticated inspection returned generic public marketing content rather than the authenticated account page.
- The route and navigation label are verified; account-specific plan or billing details are not.

## Related records
- `UPT-DISCOVER-004` — public UpToSkills Pro plan comparison and pricing snapshot.
- `UPT-AI-INTERVIEW-003` — dashboard Get Credits / Buy Credits route.

Keep all three separate:
- Public `/subscription` describes advertised plans and benefits.
- `/student-dashboard/subscription` is the account-level dashboard destination, whose actual contents remain unknown.
- Buy Credits is a separate credits-purchase entry point; its authenticated checkout UI was also not exposed.

The dated public pricing/credit claims in `UPT-DISCOVER-004` must not be treated as the student's current subscription state.

## Unknowns
- Current plan display and actual entitlements.
- Billing/payment history, invoices and transactions.
- Renewal, auto-renewal, cancellation, upgrade or downgrade controls.
- Payment states, refund eligibility and workflows.
- How changes affect AI Interview/AI Assessment credits and feature access.

## Assistant guidance
Share the route for navigation. For current plan, billing, renewal or payment questions, do not invent account-specific details; the authenticated page and connected account data would be required.
