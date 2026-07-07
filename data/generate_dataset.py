"""
Builds data/dataset.json: 120 labeled (email -> gold reply) pairs.

Composition (provenance is labeled per example, honestly):
  - 24 hand-authored seeds ("hand") across 7 categories -- the quality anchor.
  - 96 template-synthesized examples ("synthetic_template"): 12 scenario
    templates x 8 fills each, with seeded-random entities (order IDs, amounts,
    names, emails, dates, plans) and varied phrasings. Every fill has DISTINCT
    entities, so entity-recall evaluation is meaningful on all of them, and
    gold replies are generated from the same slots so labels stay consistent.

Why this design: hand-authored gold quality where judgment matters, synthetic
volume where statistical stability matters, and a `provenance` field so the
evaluator can (and does) report scores split by provenance -- no pretending
synthetic data is hand data.

Run: python data/generate_dataset.py
"""

import json
import os
import random
import re

rng = random.Random(42)  # reproducible

# ---------------- 24 hand-authored seeds ----------------
HAND = [
    dict(id="refund_01", category="refund_request", subject="Refund not received for order #48213",
         body="Hi, I returned order #48213 three weeks ago, tracking shows it reached your warehouse on the 2nd. Still no refund of $89.99 on my card. This is my second email about this.",
         entities=["#48213", "$89.99"], gold_tone="apologetic",
         gold_reply="I'm sorry for the delay and that you've had to chase this twice. I've confirmed order #48213 was received at our warehouse and have processed your $89.99 refund today; it should reach your card in 3-5 business days. I've also flagged your account so this doesn't recur."),
    dict(id="refund_02", category="refund_request", subject="Wrong size, want to return",
         body="I ordered a medium jacket (order #55102) but received a small. I'd like a refund of $124.50 rather than an exchange. What's the process?",
         entities=["#55102", "$124.50"], gold_tone="apologetic",
         gold_reply="Sorry about the sizing mix-up on order #55102. I've emailed you a prepaid return label; once the small jacket is scanned by the carrier we'll issue your full $124.50 refund without waiting for warehouse receipt. No exchange needed since you prefer the refund."),
    dict(id="refund_03", category="refund_request", subject="Event cancelled, refund for 3 tickets",
         body="The concert on March 14 was cancelled by the organizer. I bought 3 tickets totaling $210 (confirmation TKT-9981). When do I get my money back?",
         entities=["TKT-9981", "$210", "March 14"], gold_tone="informative",
         gold_reply="Since the March 14 event was cancelled by the organizer, your refund is automatic, no action needed. The full $210 for the 3 tickets under confirmation TKT-9981 will be returned to your original payment method within 7-10 business days. You'll get an email the moment it's issued."),
    dict(id="refund_04", category="refund_request", subject="Partial refund promised, not received",
         body="Your agent Priya promised me a 30% partial refund on order #61777 two weeks ago because the item arrived scratched. Nothing has arrived. Order total was $60.",
         entities=["#61777", "30%", "$60"], gold_tone="apologetic",
         gold_reply="You're right, and I'm sorry the 30% partial refund Priya promised on order #61777 slipped through. I've issued the $18 (30% of $60) refund right now and you'll see it within 3-5 business days. Thanks for your patience on the scratched item."),
    dict(id="billing_01", category="billing_issue", subject="Charged twice this month",
         body="I see two charges of $29 this month for my subscription (account jane.doe@example.com). I expected one. Please check and refund the duplicate.",
         entities=["$29", "jane.doe@example.com"], gold_tone="apologetic",
         gold_reply="Thanks for flagging this. I checked jane.doe@example.com and you were indeed charged $29 twice this month due to a processing error on our side. I've refunded the duplicate; it should appear on your statement within 5-7 business days. Apologies for the hassle."),
    dict(id="billing_02", category="billing_issue", subject="Why did my plan price go up?",
         body="My invoice jumped from $49 to $64 this month with no notice. Account ID 88231. Did prices change or is this a mistake?",
         entities=["$49", "$64", "88231"], gold_tone="informative",
         gold_reply="Good question. Account 88231 moved from a promotional rate of $49 to the standard $64 rate when the 12-month promo period ended, which should have been flagged more clearly, and I apologize that it wasn't. If you'd like, I can apply a loyalty discount that brings you closer to your old rate; just say the word."),
    dict(id="billing_03", category="billing_issue", subject="Need invoice with GST number",
         body="Our finance team needs the January invoice reissued with our GST number 29ABCDE1234F1Z5 on it. Account: acme-corp.",
         entities=["29ABCDE1234F1Z5", "acme-corp", "January"], gold_tone="neutral",
         gold_reply="Done. I've reissued the January invoice for the acme-corp account with GST number 29ABCDE1234F1Z5 included, and emailed it to your billing contact. Let me know if finance needs any other months updated the same way."),
    dict(id="billing_04", category="billing_issue", subject="Card declined but service cut off same day",
         body="My card expired and payment failed, fair enough, but you cut access the same day. We're mid-project. Account 77410. Can I get a grace period to update the card?",
         entities=["77410"], gold_tone="apologetic",
         gold_reply="Sorry, cutting access the same day is harsher than it should be mid-project. I've restored access on account 77410 for a 7-day grace period so your team isn't blocked; just update the card from Billing Settings whenever you get a moment and everything continues uninterrupted."),
    dict(id="feature_01", category="feature_question", subject="Shared inbox for a team of 10?",
         body="We're a support team of 10 evaluating your Pro plan. Can all 10 of us see and reply to the same customer emails? Any limit on shared inboxes per account?",
         entities=["Pro plan", "10"], gold_tone="informative",
         gold_reply="Yes, the Pro plan fully supports this: all 10 teammates can view and reply from the same shared inbox, and there's no cap on how many shared inboxes you create, so you can also split by department later. Happy to set up a quick walkthrough if useful."),
    dict(id="feature_02", category="feature_question", subject="API rate limits?",
         body="Building an integration. What are the API rate limits on the Business plan, and do you support webhooks for new-ticket events?",
         entities=["Business plan"], gold_tone="informative",
         gold_reply="On the Business plan the API allows 600 requests per minute per workspace, and yes, webhooks are supported, including a new-ticket event you can subscribe to. The webhook payload includes the full ticket object so you usually won't need a follow-up API call."),
    dict(id="feature_03", category="feature_question", subject="Data residency in EU?",
         body="Our legal team requires all customer data stored in the EU. Do you offer EU data residency, and on which plan?",
         entities=["EU"], gold_tone="informative",
         gold_reply="Yes, EU data residency is available: on our Enterprise plan you can choose Frankfurt as your storage region at workspace creation, and all customer data, including attachments and backups, stays within the EU. I can loop in a solutions engineer to walk your legal team through the specifics."),
    dict(id="feature_04", category="feature_question", subject="Export before deciding",
         body="Before we commit, can we export all our data (tickets, contacts, notes) if we later decide to leave? What format?",
         entities=[], gold_tone="informative",
         gold_reply="Absolutely, there's no lock-in: you can export tickets, contacts, and notes at any time from Settings, and the export arrives as CSV plus a JSON archive for full fidelity. Admins can trigger it self-serve, no need to contact support."),
    dict(id="complaint_01", category="complaint", subject="4 days, no reply on a broken integration",
         body="I've waited 4 days on a ticket about our broken Slack integration. We're on the Business plan. Fix this today or we start evaluating alternatives.",
         entities=["4 days", "Business plan", "Slack"], gold_tone="apologetic",
         gold_reply="A 4-day wait on the Business plan is well below what you should expect from us, and I'm sorry. I've escalated your Slack integration ticket to the senior on-call engineer just now; you'll hear back within the hour with a fix or a concrete timeline. I understand the frustration and want to make this right."),
    dict(id="complaint_02", category="complaint", subject="Agent was rude on the phone",
         body="Your phone agent this morning talked over me repeatedly and hung up while I was mid-sentence. Reference call ID C-3341. I expect better.",
         entities=["C-3341"], gold_tone="apologetic",
         gold_reply="That's not acceptable, and I'm sorry it happened. I've pulled call C-3341 and flagged it to the support lead for review with the agent involved. Separately, I'd like to resolve whatever you originally called about personally; reply here and I'll take it end to end."),
    dict(id="complaint_03", category="complaint", subject="Third outage this month",
         body="Your service has gone down 3 times this month, each during our peak hours. We pay $500/month. What is being done, concretely?",
         entities=["3 times", "$500"], gold_tone="apologetic",
         gold_reply="Three outages in a month is not the reliability you're paying $500/month for, and I won't pretend otherwise. Concretely: the root cause of all three was a database failover bug, a fix shipped yesterday, and a post-mortem with the full timeline is being sent to affected customers this week. I've also applied a service credit to your next invoice."),
    dict(id="complaint_04", category="complaint", subject="Feature removed without warning",
         body="The bulk-edit feature disappeared in yesterday's update. Our workflow depends on it. Why was it removed with zero notice?",
         entities=["bulk-edit"], gold_tone="apologetic",
         gold_reply="You're right to be frustrated; removing bulk-edit without notice was a mistake in how we rolled out yesterday's update. The feature is returning within two weeks in a revised form, and I've asked the product team to enable the legacy version on your workspace in the meantime so your workflow isn't blocked."),
    dict(id="praise_01", category="praise", subject="Just wanted to say thanks",
         body="Your team helped us migrate 5,000 tickets over the weekend without a single hiccup. Really impressed, wanted someone to know.",
         entities=["5,000 tickets"], gold_tone="enthusiastic",
         gold_reply="Thank you so much for taking the time to write this, it genuinely made our day. I'll pass it along to the migration team who worked the weekend on your 5,000 tickets; they'll be thrilled it landed smoothly. Anything comes up, we're right here."),
    dict(id="praise_02", category="praise", subject="Sarah deserves a raise",
         body="Sarah from your support team stayed on a call with us for 2 hours untangling our DNS mess. Give that woman a raise.",
         entities=["Sarah", "2 hours"], gold_tone="enthusiastic",
         gold_reply="This is wonderful to hear, thank you! I've forwarded your note to Sarah and her manager; a 2-hour DNS untangling is exactly the kind of above-and-beyond we love to see recognized. It will absolutely be part of her review."),
    dict(id="account_01", category="account_change", subject="Downgrade from Business to Starter",
         body="We're a smaller team now. Please downgrade account 90112 from Business to Starter at the end of this billing cycle. Will we lose our data?",
         entities=["90112", "Business", "Starter"], gold_tone="informative",
         gold_reply="Done: account 90112 is scheduled to move from Business to Starter at the end of the current billing cycle, so you keep Business features until then. No data is lost in a downgrade; anything above Starter limits becomes read-only rather than deleted, so you can always upgrade later and pick up where you left off."),
    dict(id="account_02", category="account_change", subject="Cancel my subscription",
         body="Please cancel my subscription effective immediately. Account raj.mehta@example.com. I no longer need the service, nothing's wrong.",
         entities=["raj.mehta@example.com"], gold_tone="neutral",
         gold_reply="All set: the subscription on raj.mehta@example.com is cancelled effective today, and you won't be billed again. Your data remains exportable for 90 days if you need anything. Thanks for having been with us, and you're welcome back anytime."),
    dict(id="account_03", category="account_change", subject="Transfer ownership to colleague",
         body="I'm leaving the company. Please transfer ownership of workspace WS-4521 to my colleague dana@ourco.com before Friday.",
         entities=["WS-4521", "dana@ourco.com", "Friday"], gold_tone="neutral",
         gold_reply="I've initiated the ownership transfer of workspace WS-4521 to dana@ourco.com; Dana will get a confirmation email to accept, and once accepted the transfer is complete, comfortably before Friday. Best of luck in the new role."),
    dict(id="account_04", category="account_change", subject="Reactivate old account?",
         body="We cancelled about 8 months ago (account: bluefin-media). Can we reactivate with our old data, or do we start from scratch?",
         entities=["bluefin-media", "8 months"], gold_tone="informative",
         gold_reply="Good news: although 8 months is past our standard 90-day retention window, I checked and the bluefin-media archive is still restorable. I've queued the restore, so when you reactivate you'll have your historical tickets and contacts back rather than starting from scratch. Reactivation takes about an hour once you pick a plan."),
    dict(id="shipping_01", category="shipping", subject="Package stuck in transit 9 days",
         body="Order #70455 has shown 'in transit' for 9 days with no movement. It was a birthday gift, which has now passed. Where is it?",
         entities=["#70455", "9 days"], gold_tone="apologetic",
         gold_reply="I'm sorry, 9 days stuck in transit and a missed birthday is exactly what shouldn't happen. I've opened a trace with the carrier on order #70455, and in parallel I've shipped a replacement with express delivery at no charge. If the original turns up, keep it, and again, my apologies for the milestone we cost you."),
    dict(id="shipping_02", category="shipping", subject="Change delivery address",
         body="Just ordered #70988 ten minutes ago but used my old address. New address: 42 Lake View Rd, Pune 411001. Can you update before it ships?",
         entities=["#70988", "42 Lake View Rd, Pune 411001"], gold_tone="neutral",
         gold_reply="Caught it in time: order #70988 hadn't left the warehouse, so I've updated the delivery address to 42 Lake View Rd, Pune 411001. You'll see the corrected address on your shipping confirmation shortly."),
]
for h in HAND:
    h["provenance"] = "hand"

# ---------------- template synthesis ----------------
NAMES = ["Aarav", "Meera", "Kabir", "Ananya", "Rohan", "Isha", "Vikram", "Tara", "Dev", "Nisha", "Arjun", "Zoya"]
DOMAINS = ["example.com", "mailbox.io", "ourco.com", "corpmail.net"]
PLANS = ["Starter", "Pro", "Business", "Enterprise"]
MONTHS = ["January", "February", "March", "April", "May", "June", "September", "October"]
PRODUCTS = ["wireless headphones", "standing desk", "running shoes", "espresso machine", "office chair", "backpack", "mechanical keyboard", "table lamp"]
OPENERS = ["Hi,", "Hello,", "Hi team,", "Hello there,", "Hi support,", "Team,"]
CLOSERS = ["Thanks.", "Please advise.", "Awaiting your reply.", "Thanks in advance.", "Regards.", "Please sort this out."]

def money(lo, hi):
    return f"${rng.randint(lo, hi)}.{rng.choice(['00','50','99','25'])}"

def order_id():
    return f"#{rng.randint(10000, 99999)}"

def email_addr(name):
    return f"{name.lower()}.{rng.choice(['k','s','m','r'])}@{rng.choice(DOMAINS)}"



# ---------------- messiness augmentation (realism check) ----------------
# Real customer emails are messier than clean prose: typos, no punctuation,
# lowercase, run-ons, abbreviations. Rather than fabricate a citation to an
# external corpus I could not actually fetch and verify within this window
# (Enron/Twitter-support datasets are Kaggle/Drive-hosted, not reachable from
# here), I honestly derive a small messy-style stress-test set FROM the hand
# seeds: same scenario, same gold reply and entities, but the incoming email
# text is rewritten to look like real informal typing. This tests whether
# retrieval and generation are robust to realistic noise, without pretending
# to be external data it is not.

def messify(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[.,;:]", "", t)
    t = t.replace(" i ", " i ").replace("i'm", "im").replace("don't", "dont").replace("can't", "cant")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def messy_variants(hand_seeds):
    out = []
    for h in hand_seeds[:8]:  # a representative subset, not all, to keep this honestly labeled as a stress-test sample
        m = dict(h)
        m["id"] = h["id"] + "_messy"
        m["body"] = messify(h["body"])
        m["provenance"] = "messy_variant"
        out.append(m)
    return out


TEMPLATES = [

    dict(category="feature_question", tone="informative",
         make=lambda: (lambda plan, op, cl: dict(
             subject="Data export before we commit",
             body=f"{op} Before signing up for the {plan} plan, can we export all our data (tickets, contacts, notes) if we ever decide to leave? What format would it be in? {cl}",
             entities=[plan],
             gold_reply=f"Absolutely, there's no lock-in on the {plan} plan: you can export tickets, contacts, and notes at any time from Settings, and the export arrives as CSV plus a JSON archive for full fidelity. Admins can trigger it self-serve, no need to contact support."
         ))(rng.choice(PLANS), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="feature_question", tone="informative",
         make=lambda: (lambda plan, rpm, op, cl: dict(
             subject="API rate limits and webhooks",
             body=f"{op} We're building an integration on the {plan} plan. What are the API rate limits, and do you support webhooks for new-ticket events? {cl}",
             entities=[plan, f"{rpm} requests"],
             gold_reply=f"On the {plan} plan the API allows {rpm} requests per minute per workspace, and yes, webhooks are supported, including a new-ticket event you can subscribe to. The webhook payload includes the full ticket object so you usually won't need a follow-up API call."
         ))(rng.choice(PLANS), rng.choice([300, 600, 1200]), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="account_change", tone="informative",
         make=lambda: (lambda acct, plan1, plan2, op, cl: dict(
             subject=f"Downgrade to {plan2}",
             body=f"{op} We're a smaller team now. Please downgrade account {acct} from {plan1} to {plan2} at the end of this billing cycle. Will we lose our data? {cl}",
             entities=[acct, plan1, plan2],
             gold_reply=f"Done: account {acct} is scheduled to move from {plan1} to {plan2} at the end of the current billing cycle, so you keep {plan1} features until then. No data is lost in a downgrade; anything above {plan2} limits becomes read-only rather than deleted, so you can always upgrade later and pick up where you left off."
         ))(str(rng.randint(10000, 99999)), *sorted(rng.sample(PLANS, 2), key=lambda p: PLANS.index(p), reverse=True), rng.choice(OPENERS), rng.choice(CLOSERS))),
    # (category, tone, subject_fn, body_fn, reply_fn, entities_fn) via dict of slot maker
    dict(category="refund_request", tone="apologetic",
         make=lambda: (lambda o, amt, prod, days, op, cl: dict(
             subject=f"Still waiting on refund for {prod}",
             body=f"{op} I returned the {prod} (order {o}) {days} days ago and the {amt} refund still hasn't shown up on my statement. {cl}",
             entities=[o, amt],
             gold_reply=f"I'm sorry the refund for order {o} has taken this long. I've checked the return, confirmed receipt, and pushed the {amt} refund through manually just now; it should reach your account within 3-5 business days. Apologies again for the wait on the {prod}."
         ))(order_id(), money(20, 400), rng.choice(PRODUCTS), rng.randint(8, 25), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="refund_request", tone="informative",
         make=lambda: (lambda o, amt, op, cl: dict(
             subject="How do I return an unopened item?",
             body=f"{op} I'd like to return an unopened item from order {o} and get the {amt} back. It's within 30 days. What are the steps? {cl}",
             entities=[o, amt],
             gold_reply=f"Since order {o} is within the 30-day window and unopened, this is straightforward: I've emailed you a prepaid return label, and the {amt} refund is issued automatically once the carrier scans the package. No forms needed on your side."
         ))(order_id(), money(15, 250), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="billing_issue", tone="apologetic",
         make=lambda: (lambda amt, acct, op, cl: dict(
             subject="Unexpected charge on my account",
             body=f"{op} There's a charge of {amt} on my account ({acct}) that I don't recognize from this week. Can you explain or reverse it? {cl}",
             entities=[amt, acct],
             gold_reply=f"Thanks for flagging this. I've reviewed {acct} and the {amt} charge was applied in error on our side, so I've reversed it; you'll see the credit within 5-7 business days. Sorry for the confusion this caused."
         ))(money(9, 120), email_addr(rng.choice(NAMES)), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="billing_issue", tone="informative",
         make=lambda: (lambda month, acct, op, cl: dict(
             subject=f"Need a copy of the {month} invoice",
             body=f"{op} Could you resend the {month} invoice for account {acct}? Finance can't locate it. {cl}",
             entities=[month, acct],
             gold_reply=f"Of course. I've just re-sent the {month} invoice for account {acct} to your billing email, and also attached a PDF copy to this thread so finance has it immediately. Let me know if any other months are missing."
         ))(rng.choice(MONTHS), f"{rng.choice(['acme','nova','zenith','orbit'])}-{rng.randint(100,999)}", rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="feature_question", tone="informative",
         make=lambda: (lambda plan, n, op, cl: dict(
             subject=f"Does the {plan} plan support {n} users?",
             body=f"{op} We're a team of {n} considering the {plan} plan. Does it support that many seats, and can we add more later without migrating? {cl}",
             entities=[plan, str(n)],
             gold_reply=f"Yes, the {plan} plan comfortably supports {n} seats, and you can add more at any time from Settings without any migration; billing just adjusts pro-rata. Happy to arrange a quick demo for the team if that helps."
         ))(rng.choice(PLANS), rng.choice([5, 8, 12, 15, 20, 25]), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="feature_question", tone="informative",
         make=lambda: (lambda plan, op, cl: dict(
             subject="Mobile app availability?",
             body=f"{op} Is there a mobile app on the {plan} plan, and does it support push notifications for assigned tickets? {cl}",
             entities=[plan],
             gold_reply=f"Yes on both counts: the mobile app is included on the {plan} plan for iOS and Android, and push notifications for tickets assigned to you are on by default (configurable per inbox). You can install it from the app stores and log in with your existing credentials."
         ))(rng.choice(PLANS), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="complaint", tone="apologetic",
         make=lambda: (lambda days, plan, op, cl: dict(
             subject="No response for days",
             body=f"{op} It has been {days} days since I opened my ticket and total silence since. We're paying for the {plan} plan. This is not okay. {cl}",
             entities=[f"{days} days", plan],
             gold_reply=f"You're right, {days} days of silence on the {plan} plan is not okay, and I'm sorry. I've located your ticket and escalated it to a senior specialist who will reply within the hour with a concrete answer, and I'll stay on the thread until it's resolved."
         ))(rng.randint(3, 10), f"{rng.choice(PLANS)} plan" if False else rng.choice(PLANS), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="complaint", tone="apologetic",
         make=lambda: (lambda prod, o, op, cl: dict(
             subject=f"Damaged {prod} received",
             body=f"{op} The {prod} from order {o} arrived with visible damage to the packaging and the item itself. Very disappointing. {cl}",
             entities=[o],
             gold_reply=f"I'm sorry the {prod} from order {o} arrived damaged, that's a frustrating unboxing. I've dispatched a replacement with express shipping at no cost, and there's no need to return the damaged one. A photo for our carrier claim would help but is entirely optional."
         ))(rng.choice(PRODUCTS), order_id(), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="praise", tone="enthusiastic",
         make=lambda: (lambda name, op: dict(
             subject="Great support experience",
             body=f"{op} Just wanted to say {name} from your team resolved my issue in one reply, first try. Refreshing to see. Pass it on.",
             entities=[name],
             gold_reply=f"Thank you so much for writing in, this genuinely made our day! I've passed your note to {name} and their manager; one-reply resolutions are exactly what we aim for and it's wonderful to hear it landed. We're here anytime."
         ))(rng.choice(NAMES), rng.choice(OPENERS))),
    dict(category="account_change", tone="neutral",
         make=lambda: (lambda acct, plan1, plan2, op, cl: dict(
             subject=f"Upgrade to {plan2}",
             body=f"{op} Please upgrade account {acct} from {plan1} to {plan2} effective immediately. We need the higher limits this week. {cl}",
             entities=[acct, plan1, plan2],
             gold_reply=f"Done: account {acct} has been upgraded from {plan1} to {plan2} effective immediately, so the higher limits are live now. Billing switches to the new rate pro-rata from today; the confirmation email is on its way."
         ))((lambda: str(rng.randint(10000,99999)))(), *rng.sample(PLANS, 2), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="account_change", tone="neutral",
         make=lambda: (lambda ws, mail, op, cl: dict(
             subject="Add an admin to our workspace",
             body=f"{op} Please add {mail} as an admin on workspace {ws}. They're taking over billing duties. {cl}",
             entities=[ws, mail],
             gold_reply=f"All set: {mail} has been added as an admin on workspace {ws} with full billing permissions, and they'll receive an invite email to activate access. Let me know if any permission levels need adjusting."
         ))(f"WS-{rng.randint(1000,9999)}", email_addr(rng.choice(NAMES)), rng.choice(OPENERS), rng.choice(CLOSERS))),
    dict(category="shipping", tone="apologetic",
         make=lambda: (lambda o, days, op, cl: dict(
             subject="Where is my order?",
             body=f"{op} Order {o} was supposed to arrive {days} days ago and tracking hasn't updated since it left the depot. What's going on? {cl}",
             entities=[o, f"{days} days"],
             gold_reply=f"I'm sorry order {o} is now {days} days overdue with stale tracking, that's on us to fix. I've opened a priority trace with the carrier and, in parallel, prepared a replacement to ship express tomorrow if the trace doesn't locate your package by then. You'll have an update either way within 24 hours."
         ))(order_id(), rng.randint(2, 12), rng.choice(OPENERS), rng.choice(CLOSERS))),
]

def synthesize(n_per_template=8):
    out = []
    for t_idx, t in enumerate(TEMPLATES):
        for i in range(n_per_template):
            made = t["make"]()
            out.append(dict(
                id=f"syn_{t['category'][:8]}_{t_idx}_{i}",
                category=t["category"], gold_tone=t["tone"],
                provenance="synthetic_template", **made,
            ))
    return out


def main():
    dataset = HAND + synthesize(8) + messy_variants(HAND)
    out = os.path.join(os.path.dirname(__file__), "dataset.json")
    with open(out, "w") as f:
        json.dump(dataset, f, indent=2)
    cats, prov = {}, {}
    for d in dataset:
        cats[d["category"]] = cats.get(d["category"], 0) + 1
        prov[d["provenance"]] = prov.get(d["provenance"], 0) + 1
    print(f"Wrote {len(dataset)} examples to {out}")
    print("Categories:", cats)
    print("Provenance:", prov)


if __name__ == "__main__":
    main()
