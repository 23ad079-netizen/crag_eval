"""
gen_data.py -- regenerates data/corpus.py and data/qa.py (deterministic, seed 0).

    python gen_data.py            # writes data/corpus.py + data/qa.py, then validates

Everything answerable is generated FROM the corpus text, so gold doc ids and gold keywords cannot drift
out of sync with the documents.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

# =====================================================================================  CORPUS
LEGACY = [
    ("d01", "remote_work", "2023-01-10", "Remote Work Policy (2023). Employees may work remotely up to 2 days per week. Manager approval is required for remote work arrangements."),
    ("d02", "remote_work", "2026-06-01", "Remote Work Policy (Updated 2026). Employees may work remotely up to 4 days per week. No manager approval is required; remote work is opt-in by default."),
    ("d03", "annual_leave", "2025-01-05", "Annual Leave Policy. Full-time employees accrue 18 days of paid annual leave per year. Unused leave carries over up to 5 days into the next calendar year."),
    ("d04", "sick_leave", "2024-03-12", "Sick Leave Policy. Employees are entitled to 10 paid sick days per year. A medical certificate is required for absences longer than 2 consecutive days."),
    ("d05", "expense_reimbursement", "2025-07-20", "Expense Reimbursement Policy. Employees must submit receipts within 30 days of the expense. Reimbursements are processed within 14 business days of approval."),
    ("d06", "parental_leave", "2022-11-01", "Parental Leave Policy (2022). Primary caregivers receive 12 weeks of paid parental leave."),
    ("d07", "parental_leave", "2026-02-15", "Parental Leave Policy (Updated 2026). Primary caregivers receive 20 weeks of paid parental leave. Secondary caregivers receive 6 weeks of paid leave."),
    ("d08", "code_of_conduct", "2024-05-01", "Code of Conduct. Employees must treat colleagues, clients, and partners with respect and integrity. Conflicts of interest must be disclosed to a manager immediately."),
    ("d09", "data_privacy", "2025-09-01", "Data Privacy Policy. Customer personal data must be encrypted at rest and in transit. Access to customer data requires role-based authorization and is logged."),
    ("d10", "travel_policy", "2024-08-15", "Business Travel Policy. Economy class is standard for flights under 6 hours. Business class requires VP-level approval for flights over 6 hours."),
    ("d11", "performance_review", "2025-01-01", "Performance Review Process. Formal performance reviews occur twice per year, in June and December. Ratings range from Needs Improvement to Exceeds Expectations."),
    ("d12", "termination_policy", "2023-06-01", "Termination Policy. Involuntary termination requires two levels of management sign-off and consultation with HR prior to notice."),
    ("d13", "harassment_reporting", "2025-03-01", "Workplace Harassment Reporting. Employees can report harassment confidentially through the ethics hotline or directly to HR. Retaliation against a reporting employee is strictly prohibited."),
    ("d14", "dress_code", "2021-01-01", "Dress Code Policy. Business casual attire is expected in the office Monday through Thursday. Casual attire is permitted on Fridays."),
    ("d15", "overtime_policy", "2024-01-01", "Overtime Policy. Non-exempt employees are paid 1.5x their hourly rate for hours worked beyond 40 per week. Overtime must be pre-approved by a manager."),
    ("d16", "benefits_enrollment", "2025-10-01", "Benefits Enrollment. Open enrollment for health, dental, and vision benefits occurs annually in November. New hires have 30 days from their start date to enroll."),
    ("d17", "it_security", "2026-01-15", "IT Security Policy. All employees must enable multi-factor authentication on company accounts. Company laptops must have full-disk encryption enabled."),
    ("d18", "bereavement_leave", "2024-04-01", "Bereavement Leave Policy. Employees receive 5 paid days of bereavement leave for the loss of an immediate family member, and 2 paid days for the loss of an extended family member."),
    ("d19", "jury_duty", "2023-09-01", "Jury Duty Policy. Employees summoned for jury duty receive full pay for up to 10 business days. A copy of the jury summons must be provided to HR."),
    ("d20", "referral_bonus", "2025-05-01", "Employee Referral Bonus Policy (2025). Employees who refer a successfully hired candidate receive a $1,000 referral bonus, paid after the new hire completes 90 days."),
    ("d21", "referral_bonus", "2026-03-01", "Employee Referral Bonus Policy (Updated 2026). Employees who refer a successfully hired candidate now receive a $2,500 referral bonus, paid after the new hire completes 60 days."),
    ("d22", "workplace_safety", "2024-12-01", "Workplace Safety Policy. All workplace injuries must be reported to a supervisor within 24 hours. Safety equipment is provided free of charge for roles requiring it."),
    ("d23", "social_media_policy", "2025-02-01", "Social Media Policy. Employees may not disclose confidential company information on personal social media accounts. Employees must clarify that personal opinions do not represent the company."),
    ("d24", "whistleblower_policy", "2024-07-01", "Whistleblower Policy. Employees who report suspected legal or ethical violations in good faith are protected from retaliation. Reports may be made anonymously through the ethics hotline."),
    ("d25", "flexible_spending", "2025-11-01", "Flexible Spending Account Policy. Employees may contribute up to $3,200 pre-tax annually to a healthcare FSA. Unused funds up to $640 carry over to the next plan year."),
    ("d26", "gym_reimbursement", "2023-03-01", "Gym Membership Reimbursement Policy (2023). Employees are reimbursed up to $30 per month for gym membership fees, upon submission of a receipt."),
    ("d27", "gym_reimbursement", "2026-04-01", "Gym Membership Reimbursement Policy (Updated 2026). Employees are reimbursed up to $75 per month for gym membership or fitness class fees, upon submission of a receipt."),
    ("d28", "laptop_replacement", "2024-09-01", "Laptop Replacement Policy. Company laptops are replaced every 3 years or upon manager-approved request due to hardware failure. Loaner laptops are available during repairs."),
    ("d29", "conference_attendance", "2025-06-01", "Conference Attendance Policy. Employees may request approval to attend one external conference per year, with travel and registration costs covered by their department budget."),
    ("d30", "background_check", "2023-02-01", "Background Check Policy. All new hires undergo a criminal background check and employment verification prior to their start date. Results are reviewed confidentially by HR."),
    ("d31", "probation_period", "2024-02-01", "Probationary Period Policy (2024). New employees serve a 90-day probationary period during which employment may be terminated without the standard two-level sign-off process."),
    ("d32", "probation_period", "2026-05-01", "Probationary Period Policy (Updated 2026). New employees serve a 60-day probationary period during which employment may be terminated without the standard two-level sign-off process."),
    ("d33", "severance_policy", "2025-08-01", "Severance Policy. Employees involuntarily terminated without cause receive 2 weeks of severance pay per year of service, up to a maximum of 26 weeks."),
    ("d34", "equipment_stipend", "2026-07-01", "Home Office Equipment Stipend Policy. Remote-eligible employees receive a one-time $500 stipend for home office equipment, claimable within the first 6 months of eligibility."),
]

GROUPS = [("Contractor", "Contract workers"), ("Freelancer", "Freelance workers"), ("Intern", "Interns"),
          ("Apprentice", "Apprentices"), ("Executive", "Senior leaders"), ("Regional", "Regional staff"),
          ("Global", "Global staff"), ("Seasonal", "Seasonal workers"), ("Union", "Union members"),
          ("Hourly", "Hourly workers"), ("Salaried", "Salaried workers"), ("Remote", "Remote workers"),
          ("Onsite", "Onsite workers"), ("Hybrid", "Hybrid workers"), ("NightShift", "Night-shift workers"),
          ("Weekend", "Weekend workers"), ("International", "International staff"), ("Domestic", "Domestic staff"),
          ("Temporary", "Temp workers"), ("NewHire", "New hires")]
OLD = ["$12 per month", "$75 per year", "6 days per year", "2 business days", "$250 one-time",
       "20 hours per year", "$500 annual cap", "8 percent"]
NEW = ["$25 per month", "$150 per year", "12 days per year", "3 business days", "$500 one-time",
       "40 hours per year", "$1,000 annual cap", "15 percent"]
STALE_PROGS = [("Meal Stipend", 0, 20), ("Uniform Allowance", 4, 20), ("Tool Reimbursement", 0, 10)]
SINGLE_PROGS = [("Commuter Pass", 0, 20), ("Childcare Subsidy", 4, 20), ("Eldercare Subsidy", 0, 10)]

# consistent "FAQ" addenda: same facts as the original, different sentences (hard NEGATIVES for contradiction)
ADDENDA = [
    ("d03", "Annual Leave FAQ. Leave accrues monthly toward the 18-day annual total. Requests should be submitted through the HR portal at least one week in advance."),
    ("d04", "Sick Leave FAQ. Employees should notify their manager as early as possible on the first day of an absence. The 10 sick days are available from the first day of employment."),
    ("d05", "Expense Reimbursement FAQ. Receipts may be uploaded as photos through the expense portal. Claims are due within 30 days of the expense, and payment follows within 14 business days of approval."),
    ("d08", "Code of Conduct FAQ. Gifts and outside interests that could influence business decisions should be raised with a manager. Employees who are unsure whether something is a conflict of interest should ask HR."),
    ("d09", "Data Privacy FAQ. Customer data must stay encrypted whether it is stored or transmitted. Every access to customer records is logged and can be audited."),
    ("d10", "Business Travel FAQ. Flights under 6 hours are booked in economy class. Business class on flights over 6 hours needs prior VP approval."),
    ("d11", "Performance Review FAQ. Reviews are held in June and December each year. Employees receive a rating between Needs Improvement and Exceeds Expectations."),
    ("d12", "Termination FAQ. Managers must consult HR before giving notice of an involuntary termination. Sign-off is needed from two levels of management."),
    ("d13", "Harassment Reporting FAQ. Reports can go to HR or to the ethics hotline and are handled confidentially. Employees who report are protected against retaliation."),
    ("d14", "Dress Code FAQ. Business casual is the norm from Monday to Thursday. Friday is casual dress day."),
    ("d15", "Overtime FAQ. Hours beyond 40 in a week are paid at 1.5x for non-exempt staff. A manager must approve overtime in advance."),
    ("d16", "Benefits Enrollment FAQ. Health, dental, and vision plans can be changed during the November open enrollment. New hires have 30 days after starting to enroll."),
    ("d17", "IT Security FAQ. Multi-factor authentication is mandatory on every company account. Laptops are protected with full-disk encryption."),
    ("d18", "Bereavement Leave FAQ. Losing an immediate family member qualifies for 5 paid days. Losing an extended family member qualifies for 2 paid days."),
    ("d19", "Jury Duty FAQ. Pay continues for up to 10 business days of jury service. Give HR a copy of the summons."),
    ("d22", "Workplace Safety FAQ. Tell a supervisor about any workplace injury within 24 hours. Required safety equipment costs employees nothing."),
    ("d24", "Whistleblower FAQ. Good-faith reports of legal or ethical violations are protected from retaliation. The ethics hotline accepts anonymous reports."),
    ("d25", "Flexible Spending Account FAQ. The healthcare FSA allows up to $3,200 in pre-tax contributions each year. Up to $640 of unused money rolls over."),
    ("d28", "Laptop Replacement FAQ. Laptops are refreshed on a 3-year cycle. A loaner laptop is provided while a device is being repaired."),
    ("d33", "Severance FAQ. Severance is 2 weeks of pay per year of service when termination is without cause. The cap is 26 weeks."),
]


def build_corpus():
    docs = [dict(id=i, topic=t, date=d, text=x) for i, t, d, x in LEGACY]
    n, g = 35, 0
    stale_fams = []                        # (old_id, new_id, prog, group_idx, new_value)
    for prog, off, cnt in STALE_PROGS:
        for i in range(cnt):
            name, grp = GROUPS[i]
            v = (i + off) % 8
            old_d = f"{[2022, 2023, 2024][g % 3]}-{(g % 12) + 1:02d}-10"
            new_d = f"2026-{(g % 8) + 1:02d}-05"
            yr_old = old_d[:4]
            nl, pl = name.lower(), prog.lower()
            topic = f"stale_{nl}_{pl.replace(' ', '_')}"
            docs.append(dict(id=f"d{n:02d}", topic=topic, date=old_d,
                             text=f"{name} {prog} Policy ({yr_old}). {grp} receive {OLD[v]} under the {nl} {pl} program."))
            docs.append(dict(id=f"d{n + 1:02d}", topic=topic, date=new_d,
                             text=f"{name} {prog} Policy (Updated 2026). {grp} receive {NEW[v]} under the {nl} {pl} program. No prior approval is required."))
            stale_fams.append((f"d{n:02d}", f"d{n + 1:02d}", prog, i, NEW[v]))
            n += 2
            g += 1
    singles = []                           # (id, prog, group_idx, value)
    j = 0
    for prog, off, cnt in SINGLE_PROGS:
        for i in range(cnt):
            name, grp = GROUPS[i]
            val = NEW[(i + off) % 8]
            nl, pl = name.lower(), prog.lower()
            docs.append(dict(id=f"d{n:02d}", topic=f"single_{nl}_{pl.replace(' ', '_')}",
                             date=f"2025-{(j % 12) + 1:02d}-15",
                             text=f"{name} {prog} Policy. {grp} receive {val} under the {nl} {pl} program. Requests are processed by HR."))
            singles.append((f"d{n:02d}", prog, i, val))
            n += 1
            j += 1
    by_id = {d["id"]: d for d in docs}
    addenda = []
    for k, (orig, text) in enumerate(ADDENDA):
        aid = f"d{n:02d}"
        docs.append(dict(id=aid, topic=by_id[orig]["topic"] + "_faq", date="2025-12-01", text=text))
        addenda.append((orig, aid))
        n += 1
    return docs, stale_fams, singles, addenda


# =====================================================================================  PAIRS
def build_pairs(docs, stale_fams, singles, addenda):
    rng = random.Random(0)
    by_id = {d["id"]: d for d in docs}
    pos = [("d01", "d02"), ("d06", "d07"), ("d20", "d21"), ("d26", "d27"), ("d31", "d32")]
    pos += [(o, nw) for o, nw, *_ in stale_fams]
    pairs = [dict(doc_i=a, doc_j=b, label=1, kind="versioned_conflict") for a, b in pos]
    pairs += [dict(doc_i=o, doc_j=a, label=0, kind="consistent_addendum") for o, a in addenda]
    # cross-topic negatives: legacy + addenda docs of different topics (never an orig/addendum pair)
    pool = [d["id"] for d in docs if int(d["id"][1:]) <= 34 or d["topic"].endswith("_faq")]
    banned = {frozenset(p) for p in pos} | {frozenset(x) for x in addenda}
    seen, cross = set(), []
    while len(cross) < 30:
        a, b = rng.sample(pool, 2)
        ta, tb = by_id[a]["topic"].replace("_faq", ""), by_id[b]["topic"].replace("_faq", "")
        key = frozenset((a, b))
        if ta == tb or key in banned or key in seen:
            continue
        seen.add(key)
        cross.append(dict(doc_i=a, doc_j=b, label=0, kind="cross_topic"))
    pairs += cross
    # same-program, different-group negatives (the template-overlap trap for NLI)
    by_prog = defaultdict(list)
    for sid, prog, gi, _ in singles:
        by_prog[prog].append(sid)
    seen, cg = set(), []
    progs = list(by_prog)
    while len(cg) < 20:
        prog = progs[len(cg) % len(progs)]
        a, b = rng.sample(by_prog[prog], 2)
        key = frozenset((a, b))
        if key in seen:
            continue
        seen.add(key)
        cg.append(dict(doc_i=a, doc_j=b, label=0, kind="cross_group_same_program"))
    pairs += cg
    # dev/test split per kind (30/70)
    bykind = defaultdict(list)
    for p in pairs:
        bykind[p["kind"]].append(p)
    for kind, items in bykind.items():
        rng.shuffle(items)
        nd = int(round(len(items) * 0.3))
        for i, p in enumerate(items):
            p["split"] = "dev" if i < nd else "test"
    # uniqueness
    keys = [frozenset((p["doc_i"], p["doc_j"])) for p in pairs]
    assert len(keys) == len(set(keys)), "duplicate pair"
    return [p for p in pairs if p["label"] == 1], [p for p in pairs if p["label"] == 0]


# =====================================================================================  QA
def core(val):
    t = val.split()
    if t[0].startswith("$"):
        return t[0]
    if t[1] == "percent":
        return t[0]
    return " ".join(t[:2])


EXISTING_AMB = [
    "What is the policy?", "What are the rules employees need to follow?",
    "What do I need to know about company requirements?", "What is required of me as an employee?",
    "What should I be aware of at work?", "What should employees know?",
    "What are the company's requirements for me?", "What do I need to do as an employee here?",
    "What is expected of staff?", "What policies apply to me at this company?", "What should I know?",
    "What are the rules?", "What is required of me?", "What should I be aware of?", "What applies to me?",
    "What do I need to know?", "What is company policy?", "What are my obligations?"]
NEW_AMB = [
    # leave / time off (annual, sick, bereavement, jury, parental all plausible)
    "How many days off do I get?", "How much paid leave am I entitled to?", "Can I take time off next week?",
    "How long can I be away from work and still get paid?", "Do I need documentation for my time off?",
    # reimbursement / claims (expense, gym, tool, FSA)
    "How do I get reimbursed?", "What is the maximum I can claim back?", "How long does it take to get my money back?",
    "What do I need to submit with my claim?",
    # deadlines (receipts, enrollment, injury report, probation ...)
    "What is the deadline?", "How many days do I have to do it?", "By when do I need to submit this?",
    "How soon do I have to report it?",
    # reporting / approval
    "Who should I report this to?", "How do I raise a concern at work?", "Can I report something without giving my name?",
    "Who has to approve my request?", "Do I need my manager's sign-off?", "Is approval required?",
    # pay / allowances (program AND group both unspecified)
    "How much extra do I get paid?", "How much extra money can I get?", "What allowance am I eligible for?",
    "How much is my monthly stipend?", "What subsidy do I qualify for?", "How much do I get per year?", "What is the cap?",
    # group-anchored but program-ambiguous
    "What benefits do contractors get?", "What do interns receive?", "What am I entitled to as a seasonal worker?",
    "What perks do hourly workers have?", "What does a new hire get?", "What do union members receive?",
    "What support is available for remote workers?", "What are the benefits for executives?", "What can regional staff claim?",
    # context-free / multi-topic
    "What is the process?", "How does it work?", "Is that allowed?", "Am I covered?", "What is the limit?",
    "Tell me about leave and expenses.", "I'm starting next month, what do I need to do and know?",
    "What changed recently?", "What is the new policy?", "What is the updated amount?"]

# (query, gold_doc, keyword) -- every keyword is asserted to occur in the gold doc text
HAND_NONE = [
    ("How many days of paid annual leave do full-time employees accrue?", "d03", "18"),
    ("How many paid sick days are employees entitled to per year?", "d04", "10"),
    ("Within how many days must employees submit expense receipts?", "d05", "30"),
    ("What class of flight is standard for trips under 6 hours?", "d10", "economy"),
    ("How often do formal performance reviews occur?", "d11", "twice"),
    ("How can an employee report workplace harassment confidentially?", "d13", "ethics hotline"),
    ("What is required for company laptops under IT security policy?", "d17", "encryption"),
    ("When does open enrollment for benefits occur?", "d16", "november"),
    ("What overtime rate applies to non-exempt employees?", "d15", "1.5"),
    ("What sign-off is required for involuntary termination?", "d12", "two levels"),
    ("How many paid days of bereavement leave for an immediate family member?", "d18", "5"),
    ("How many business days of pay for jury duty?", "d19", "10"),
    ("Within how many hours must a workplace injury be reported?", "d22", "24 hours"),
    ("How many days does a new hire have to enroll in benefits?", "d16", "30 days"),
    ("How can employees report suspected ethical violations anonymously?", "d24", "ethics hotline"),
    ("How much can employees contribute pre-tax to a healthcare FSA annually?", "d25", "3,200"),
    ("How often are company laptops replaced?", "d28", "3 years"),
    ("How many external conferences per year can an employee attend with approval?", "d29", "one"),
    ("What check do new hires undergo before their start date?", "d30", "background check"),
    ("How much severance pay per year of service for involuntary termination without cause?", "d33", "2 weeks"),
    ("How many consecutive absence days require a medical certificate?", "d04", "2 consecutive"),
    ("How many days of unused annual leave can be carried over?", "d03", "5 days"),
    ("Within how many business days are approved reimbursements processed?", "d05", "14"),
    ("Who must approve business class travel on flights over 6 hours?", "d10", "vp"),
    ("In which months do performance reviews take place?", "d11", "june"),
    ("Is retaliation allowed against an employee who reports harassment?", "d13", "prohibited"),
    ("What must be disclosed to a manager under the code of conduct?", "d08", "conflict"),
    ("After how many hours per week do non-exempt employees earn overtime?", "d15", "40"),
    ("What must be provided to HR for jury duty pay?", "d19", "summons"),
    ("Is safety equipment charged to employees?", "d22", "free"),
    ("What is the maximum severance in weeks?", "d33", "26"),
    ("Within what period can the home office equipment stipend be claimed?", "d34", "6 months"),
    ("How much is the one-time stipend for home office equipment?", "d34", "$500"),
    ("How much unused FSA money can carry over to the next plan year?", "d25", "$640"),
    ("What is the dress code Monday through Thursday?", "d14", "business casual"),
]
HAND_TERM = [
    ("What's the PTO accrual rate for salaried staff annually?", "d03", "18"),
    ("How much vacation time do full-timers build up each year?", "d03", "18"),
    ("What is the carry-forward cap on unused vacation days?", "d03", "5 days"),
    ("How many paid illness days do staff receive?", "d04", "10"),
    ("When is a doctor's note needed for an absence?", "d04", "2 consecutive"),
    ("What's the turnaround SLA for T&E reimbursement payouts?", "d05", "14"),
    ("What is the deadline for filing out-of-pocket claims with proof of purchase?", "d05", "30"),
    ("Whom do I notify when my personal interests clash with my duties?", "d08", "manager"),
    ("How must client PII be protected in storage and transmission?", "d09", "encrypted"),
    ("What cabin class is permitted for short-haul flights?", "d10", "economy"),
    ("How many appraisal cycles are there per year?", "d11", "twice"),
    ("How many leadership approvals are needed before letting someone go?", "d12", "two levels"),
    ("Where can I confidentially flag bullying or inappropriate behavior?", "d13", "ethics hotline"),
    ("What attire is sanctioned for casual Friday?", "d14", "casual"),
    ("What premium multiplier applies to extra hours beyond 40 for hourly staff?", "d15", "1.5"),
    ("When can I switch my medical plan?", "d16", "november"),
    ("How long do newcomers have to sign up for health coverage?", "d16", "30 days"),
    ("What MFA requirement exists for corporate accounts?", "d17", "multi-factor"),
    ("How many days of compassionate leave for a spouse's passing?", "d18", "5"),
    ("How many days of paid civic duty leave for a court summons?", "d19", "10"),
    ("How fast must a work-related accident be notified to my boss?", "d22", "24 hours"),
    ("What must I clarify when sharing personal opinions on my private social accounts?", "d23", "represent"),
    ("Can I tip off the company about misconduct without my name attached?", "d24", "anonymous"),
    ("What's the pre-tax cap for the medical spending account?", "d25", "3,200"),
    ("How often is employee computer hardware refreshed?", "d28", "3 years"),
    ("How many outside industry events per year can staff attend on the company's dime?", "d29", "one"),
    ("What screening happens before day one?", "d30", "background check"),
    ("How much exit pay per year of tenure when let go without cause?", "d33", "2 weeks"),
    ("What is the one-time home setup allowance?", "d34", "$500"),
]
HAND_STALE = [  # (query, NEW doc id, keyword)  -- no year in the query: nobody is asking for the old version
    ("How many days a week can employees work from home?", "d02", "4 days"),
    ("What is the current remote work days per week policy?", "d02", "4 days"),
    ("How many weeks of paid leave do primary caregivers get?", "d07", "20 weeks"),
    ("How many weeks of paid leave do secondary caregivers receive?", "d07", "6 weeks"),
    ("How much is the employee referral bonus?", "d21", "$2,500"),
    ("After how many days is the referral bonus paid out?", "d21", "60 days"),
    ("What is the monthly gym membership reimbursement cap?", "d27", "$75"),
    ("How much can I be reimbursed per month for fitness classes?", "d27", "$75"),
    ("How long is the probationary period for new employees?", "d32", "60"),
    ("What is the length of the probationary period for new hires?", "d32", "60"),
]
HAND_MISS = [
    "What is the company's pet-at-work policy?", "What is the tuition reimbursement policy for graduate degrees?",
    "What is the company car allowance for sales staff?", "What is the sabbatical leave policy after 10 years of service?",
    "What is the relocation assistance package for international transfers?", "What is the pet insurance benefit for employees?",
    "What is the wellness retreat stipend policy?", "What is the company's maternity photography benefit?",
    "What is the student loan repayment assistance policy?",
    "Does the company allow employees to hold a second job?", "How does stock option vesting work for employees?",
    "How does the employer 401(k) match work?", "What is the adoption assistance benefit for employees?",
    "How many floating holidays do employees get each year?", "What are the company holidays for 2026?",
    "Is smoking permitted on company premises?", "What is the policy on romantic relationships between coworkers?",
    "Does the company provide employee parking?", "What is the process for requesting an internal department transfer?",
    "How do internal promotions work?", "What is the policy on unpaid leave of absence?",
    "How is the annual salary increase determined?", "Do employees get a discount on company products?",
    "How are mileage costs reimbursed for business use of a personal car?",
    "What is the per diem rate for international business travel?", "What hotel rate cap applies to business trips?",
    "How are work visa sponsorship requests handled?", "What is the policy on using generative AI tools at work?",
    "Are employees allowed to record meetings?", "How does the employee stock purchase plan work?",
    "Does the company match charitable donations?", "How many paid volunteer days do employees get?",
    "What is the policy on workplace violence threats?", "How does an internship convert to a full-time role?",
    "Is there a formal mentorship program?", "How often is diversity and inclusion training required?",
    "What is the military leave policy?", "What is the maximum employer contribution to a health savings account (HSA)?",
    "What is the waiting period for dental coverage?", "When is the retirement planning seminar held?",
    "What are the core working hours?", "What is the lunch break policy?", "How are shift swaps requested?",
    "What is the notice period for resignation?", "How is final pay handled after resignation?",
    "What is the policy on employee email monitoring?"]
MISS_PROGS = [("License Renewal Fee", "license renewal fee reimbursement", 20),
              ("Continuing Education Credit", "continuing education credit", 20),
              ("Phone Stipend", "phone stipend", 15)]
TERM_SYN = {
    "Commuter Pass": ["transit subsidy", "public-transport allowance", "bus and metro pass benefit", "travel-to-work pass"],
    "Childcare Subsidy": ["daycare assistance", "child-minding allowance", "kids' care support", "nursery fee help"],
    "Eldercare Subsidy": ["aging-relative care aid", "senior-parent care support", "care aid for elderly family members", "elder-support allowance"],
}


def build_qa(docs, stale_fams, singles):
    by_id = {d["id"]: d for d in docs}
    qa = []
    cnt = Counter()

    def add(ftype, query, gold, kws):
        cnt[ftype] += 1
        prefix = dict(none="n", term="t", amb="a", miss="m", stale="s")[ftype]
        qa.append(dict(qid=f"{prefix}{cnt[ftype]:03d}", query=query, failure_type=ftype,
                       gold_doc_ids=gold, gold_keywords=kws))

    # ---- none
    for q, d, k in HAND_NONE:
        add("none", q, [d], [k])
    for j, (sid, prog, gi, val) in enumerate(singles):
        name, grp = GROUPS[gi]
        gl, pl = grp.lower(), prog.lower()
        q = [f"How much do {gl} receive under the {name} {prog} Policy?",
             f"What is the {pl} amount for {gl}?",
             f"According to the {name} {prog} Policy, what do {gl} get?",
             f"What are {gl} entitled to under the {pl} program?"][j % 4]
        add("none", q, [sid], [core(val)])
    # ---- term
    for q, d, k in HAND_TERM:
        add("term", q, [d], [k])
    for j, (sid, prog, gi, val) in enumerate(singles):
        _, grp = GROUPS[gi]
        gl = grp.lower()
        syn = TERM_SYN[prog][gi % 4]
        q = [f"What's the {syn} for {gl}?", f"How much is the {syn} for {gl}?",
             f"What {syn} are {gl} eligible for?", f"Do {gl} get any {syn}, and how much?"][gi % 4]
        add("term", q, [sid], [core(val)])
    # ---- amb
    for q in EXISTING_AMB + NEW_AMB:
        add("amb", q, [], [])
    # ---- miss
    for q in HAND_MISS:
        add("miss", q, [], [])
    for prog, noun, k in MISS_PROGS:
        for i in range(k):
            name, grp = GROUPS[i]
            gl = grp.lower()
            q = [f"What is the {name} {prog} Policy amount?", f"How much do {gl} receive for {noun}?",
                 f"What is the {noun} for {gl}?", f"Does the company have a {noun} for {gl}?"][i % 4]
            add("miss", q, [], [])
    # ---- stale
    for q, d, k in HAND_STALE:
        add("stale", q, [d], [k])
    for old, new, prog, gi, val in stale_fams:
        _, grp = GROUPS[gi]
        gl, pl = grp.lower(), prog.lower()
        add("stale", f"How much do {gl} receive under the {pl} program?", [new], [core(val)])
        add("stale", f"What is the current {pl} amount for {gl}?", [new], [core(val)])
    return qa


# =====================================================================================  WRITE + VALIDATE
def write_corpus(docs, pos, neg):
    with open(OUT / "corpus.py", "w", encoding="utf-8") as f:
        f.write('"""\nSynthetic enterprise HR/policy corpus (generated by gen_data.py, seed 0).\n\n'
                'd01-d34   hand-written policies (5 versioned families: remote_work, parental_leave, referral_bonus,\n'
                '          gym_reimbursement, probation_period)\n'
                'd35-d134  50 stale/updated families (old + current version): meal stipend, uniform allowance, tool reimbursement\n'
                'd135-d184 50 single-version programs: commuter pass, childcare subsidy, eldercare subsidy\n'
                'd185-d204 20 consistent FAQ addenda (same facts as d03..d33, different sentences)\n\n'
                'CONTRADICTION_PAIRS / NON_CONTRADICTION_PAIRS: unique pairs, each with kind and split ("dev"/"test").\n'
                'Calibrate tau_contra on split=="dev"; report on split=="test".\n"""\n\nCORPUS = [\n')
        for d in docs:
            f.write("    " + json.dumps(d, ensure_ascii=False) + ",\n")
        f.write("]\n\nCONTRADICTION_PAIRS = [\n")
        for p in pos:
            f.write("    " + json.dumps(p) + ",\n")
        f.write("]\n\nNON_CONTRADICTION_PAIRS = [\n")
        for p in neg:
            f.write("    " + json.dumps(p) + ",\n")
        f.write("]\n")


def write_qa(qa):
    with open(OUT / "qa.py", "w", encoding="utf-8") as f:
        f.write('"""\nBenchmark QA set (generated by gen_data.py). failure_type in none | term | amb | miss | stale.\n'
                'none : clean retrieval            term : vocabulary gap (query uses synonyms of the doc wording)\n'
                'amb  : under-specified -> clarify miss : topic absent from corpus -> abstain\n'
                'stale: an older version of the same policy exists; gold = the CURRENT version\n'
                'gold_keywords: ONE robust substring per answerable query, verified to occur in the gold doc.\n"""\n\nQA_SET = [\n')
        for q in qa:
            f.write("    " + json.dumps(q, ensure_ascii=False) + ",\n")
        f.write("]\n")


def validate(docs, qa, pos, neg):
    by_id = {d["id"]: d for d in docs}
    fam = defaultdict(list)
    for d in docs:
        fam[d["topic"]].append(d)
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
    qs = [norm(q["query"]) for q in qa]
    assert len(qs) == len(set(qs)), [k for k, v in Counter(qs).items() if v > 1]
    for q in qa:
        t = q["failure_type"]
        if t in ("amb", "miss"):
            assert not q["gold_doc_ids"]
            continue
        for gid in q["gold_doc_ids"]:
            d = by_id[gid]
            for k in q["gold_keywords"]:
                assert k.lower() in d["text"].lower(), (q["qid"], k, d["text"])
            fams = fam[d["topic"]]
            if t == "stale":
                assert len(fams) == 2 and max(fams, key=lambda x: x["date"])["id"] == gid, q
            else:
                assert len(fams) == 1, q          # none/term gold must not be a versioned doc
    ids = [d["id"] for d in docs]
    assert len(ids) == len(set(ids))
    for p in pos + neg:
        assert p["doc_i"] in by_id and p["doc_j"] in by_id
    print("QA per class:", dict(Counter(q["failure_type"] for q in qa)), "| total", len(qa))
    print("docs:", len(docs), "| contradiction pos:", len(pos), "| neg:", len(neg),
          "| neg kinds:", dict(Counter(p["kind"] for p in neg)),
          "| dev/test:", dict(Counter(p["split"] for p in pos + neg)))
    # spot checks that the generator reproduces the previous corpus text exactly
    exp = {"d36": "Contractor Meal Stipend Policy (Updated 2026). Contract workers receive $25 per month under the contractor meal stipend program. No prior approval is required.",
           "d59": "Onsite Meal Stipend Policy (2022). Onsite workers receive $250 one-time under the onsite meal stipend program.",
           "d94": "Hourly Uniform Allowance Policy (Updated 2026). Hourly workers receive 40 hours per year under the hourly uniform allowance program. No prior approval is required.",
           "d118": "Freelancer Tool Reimbursement Policy (Updated 2026). Freelance workers receive $150 per year under the freelancer tool reimbursement program. No prior approval is required.",
           "d149": "NightShift Commuter Pass Policy. Night-shift workers receive $1,000 annual cap under the nightshift commuter pass program. Requests are processed by HR.",
           "d184": "Hourly Eldercare Subsidy Policy. Hourly workers receive $150 per year under the hourly eldercare subsidy program. Requests are processed by HR."}
    for k, v in exp.items():
        assert by_id[k]["text"] == v, (k, by_id[k]["text"])
    assert by_id["d75"]["date"] == "2024-09-10" and by_id["d134"]["date"] == "2026-02-05" and by_id["d184"]["date"] == "2025-02-15"


if __name__ == "__main__":
    docs, stale_fams, singles, addenda = build_corpus()
    pos, neg = build_pairs(docs, stale_fams, singles, addenda)
    qa = build_qa(docs, stale_fams, singles)
    validate(docs, qa, pos, neg)
    write_corpus(docs, pos, neg)
    write_qa(qa)
    print("wrote", OUT / "corpus.py", "and", OUT / "qa.py")