# INTERNOPS-SESSIONS-001 — Personal: Active Sessions

## Source
https://internops.uptoskills.com/sessions — user-provided screenshot dated 29 November 2026.

## Page overview
Heading: **Active Sessions**. Description: “Review and manage devices currently signed in to your account.”

## Bulk action
**Revoke all sessions**. The page states that revoking immediately invalidates refresh tokens. The control was identified but not executed/tested.

## Summary cards
- Active Devices
- Current Session
- Security Control

## Individual session/device cards
Visible card structure includes:
- Device/session label and device icon
- Current-session badge where applicable
- Started timestamp
- Expires timestamp
- Individual revoke control

Cards are arranged in a multi-column grid.

## Confirmed navigation aliases
Both paths open this same Active Sessions page:
1. Sidebar: Personal → Sessions.
2. Profile page: Active Sessions → Review.

The user explicitly confirmed the equivalence.

## Unknowns
Individual revoke confirmation, effect of Revoke all on the current session, success/error feedback, exact expiration policy and device metadata beyond the visible generic card fields.

## Privacy
Do not retain device identifiers, session timestamps, active-device counts, IP addresses, account identifiers or current-session-specific state.

## Status
Session management UI and entry-point equivalence documented. Revocation behaviour not tested.
