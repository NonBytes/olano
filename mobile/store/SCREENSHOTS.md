# Screenshots

Sizes are App Store Connect's and Play Console's as checked on 2026-12-24
(Apple: App Store Connect Help, "Screenshot specifications"; Google: Play
Console Help, "Add preview assets to showcase your app"). Nothing real may
appear in a shot: no customer names, no real email addresses, no API keys.
Take the shots the list below marks as possible on the **demo deployment**,
signed in as a demo visitor, and the others on a private deployment seeded
with made-up data (see "What the public demo cannot show"). The status bar
should read 9:41 with full signal and battery (Simulator: `xcrun simctl
status_bar booted override --time 9:41 --batteryLevel 100 --cellularBars 4`).

## Required sizes

| Store | Device class | Size (portrait) | Required? | Capture on |
|---|---|---|---|---|
| App Store | iPhone 6.9" (Apple: "iPhone with Dynamic Island, large display") | 1320 x 2868 | **Yes**: provide it. It is the set the largest iPhones show, and without it Apple asks for an older large-display set instead | iPhone 17 Pro Max simulator |
| App Store | iPhone 6.3" (Apple: "iPhone with Dynamic Island, medium display") | 1206 x 2622 | **Yes**: the iPhone set Apple now names as required for every submission | iPhone 17 Pro simulator |
| App Store | iPad 13" | 2064 x 2752 | **Yes**: the app runs on iPad (`TARGETED_DEVICE_FAMILY = "1,2"`) | iPad Pro 13-inch (M5) simulator |
| Google Play | Phone | Each side 320 to 3840 px, long side at most 2.3 times the short side (a Pixel 9 Pro capture, 1280 x 2856, fits) | **Yes**, 2 to 8 (Play recommends 4 or more, at least 1080 x 1920, for featuring) | Pixel 9 Pro emulator |
| Google Play | 7" and 10" tablet | 1200 x 1920 / 1600 x 2560 class | Optional; only to be featured for tablets | |

1 to 10 screenshots per class on the App Store; 2 to 8 phone screenshots on
Play. PNG or JPEG without alpha on both stores; Play takes up to 8 MB a file.
Up to three App Previews (15 to 30 s videos) are optional. The other iPhone
and iPad classes need no set of their own: App Store Connect scales them from
the three above.

**Decision for the product owner:** keeping iPad support means a set of iPad
screenshots and an iPad review pass (App Review tests on iPad too, and a
layout problem there is a 2.1 or 4.0 rejection). Dropping iPad means
`TARGETED_DEVICE_FAMILY = "1"` in both app configurations, which is
irreversible for users who already installed it. Recommended: keep iPad, the
layout is Ionic's and adapts.

## The shot list (same order on both stores)

| # | Screen | What it shows | Caption (if captions are added) | On the public demo? |
|---|---|---|---|---|
| 1 | A conversation, a reply streaming with its steps | The core of the app | Your AI agents, working for you | Yes |
| 2 | Chats list, Pinned and folders | Several agents with avatars | Every agent in one place | Yes |
| 3 | An in-line approval in a conversation | Approve / Decline | Approve what matters with one tap | **No**: needs an approval card, and the demo has no approvals |
| 4 | Cortex list with ratings | Ideas, prototypes, projects | See what your agents are building | **No**: needs a Cortex list, and the demo's Cortex is empty |
| 5 | Voice note with its transcript | Hold to talk | Talk instead of typing | Yes |
| 6 | Inbox with approvals and an alert | | Nothing slips through | **No**: needs Inbox items, and the demo's Inbox is empty |
| 7 | Widgets on the Home Screen (iPhone only) | Agent and Approvals widgets | Your agents on your Home Screen | Agent widget only: the Approvals widget has nothing to show |
| 8 | Connect screen with Try the demo | | Connect to your Olano, or try the demo | Yes (it is the screen before any deployment) |

Use the same set in light mode; one dark-mode shot (Settings, Appearance,
Dark) among them is a nice touch but not required.

Shot 7 is for the App Store only: Android has no widgets, so it never goes
into the Play set. Shot 5 shows the transcript on both platforms; on Android
the deployment makes it, not the phone.

### What the public demo cannot show

The demo box runs no heartbeat and no Cortex by design (`DEMO.md`, section 2,
"No background work"), so a visitor there has no Cortex items, no approvals
and no alerts. Shots 3, 4 and 6 are therefore **not possible on the public
demo**, and neither is the Approvals half of shot 7. Two ways to deal with
that:

- Take those shots on a private, Olano-owned deployment seeded like the demo
  (made-up agents and content only), where Cortex and the heartbeat run and
  one agent has an action that asks for approval. Never switch background
  work on on the public demo for a screenshot: it would spend the demo's
  credits outside every visitor limit.
- Or leave them out. Shots 1, 2, 5 and 8 alone are inside both stores'
  minimums.

A screenshot has to show what the app really does, so a shot from the private
deployment must be a real capture of the app there, not an edited picture of
the demo.

## Producing them

- The end-to-end suite already walks every one of these screens in an
  iPhone-sized browser and saves a picture of each when
  `OLANO_MOBILE_SHOTS=<dir>` is set (see the README). Those are 1179 x 2556
  browser renders, good for drafting the set and the captions, but **not** for
  upload: the stores want device-size captures, and the browser shows no
  native status bar or widgets.
- Final shots: run the app in the iOS Simulator and the Android emulator (a
  Mac with Xcode for iOS; Android Studio for Android) against the demo
  deployment, or the private one for shots 3, 4 and 6, and capture with
  `xcrun simctl io booted screenshot <file>.png` and
  `adb exec-out screencap -p > <file>.png`.
- Keep the source captures and any captioned versions outside the repository
  (they are large); record where they live in `SUBMISSION.md`'s last step.
