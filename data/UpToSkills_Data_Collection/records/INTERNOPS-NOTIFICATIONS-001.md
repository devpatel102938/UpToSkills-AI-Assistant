# INTERNOPS-NOTIFICATIONS-001 — Personal: Notifications

## Source
https://internops.uptoskills.com/notifications — user-provided screenshot dated 29 November 2026.

## Page overview
Heading: **Notifications**. The page shows an unread-activity summary and bulk actions:
- **Delete all**
- **Mark all read**

## Filters
- All
- Unread
- Read

A result indicator shows how many notifications are currently listed.

## Individual notification card schema
Each card visibly includes:
- Notification icon
- Message/title
- Relative or absolute timestamp
- Mark-as-read/checkmark action
- Delete/trash action

## Generic notification message patterns
- `Task due [time]: [task title]`
- `Your attendance for [date] has been marked as [status]`
- `Meeting scheduled: [meeting title] ([date/time])`
- `A reviewer marked your daily activity as [review status]`

The user requested collection of the message format, not a transcription of all individual messages.

## Observed display anomaly
One item displayed a raw JSON-style object rather than a formatted notification. Its embedded user identifier and message text are not retained.

## Related modules
Notification categories can relate to Tasks, Attendance, Meetings, Daily Activity, Ratings and Requests. These are cross-module relationships, not a claim that every module always generates notifications.

## Unknowns
Filter behaviour/count logic, bulk-action confirmations, individual mark/delete behaviour, notification detail opening, pagination/retention and handling of malformed JSON-style messages.

## Privacy
Do not store personal notification history, user IDs, private message contents, timestamps or account-specific counts.

## Status
Notification format, filters and controls documented. Actions not tested.
