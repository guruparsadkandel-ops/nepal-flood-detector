"""Email the people on the alert list when a run finds something new.

Uses SMTP settings from the environment (GitHub secrets), so no address or password is in the code:
    ALERT_EMAILS    comma-separated list of recipients
    SMTP_HOST       e.g. smtp.gmail.com
    SMTP_PORT       e.g. 465 (SSL) or 587 (STARTTLS)
    SMTP_USER       the sending account
    SMTP_PASSWORD   its password (for Gmail: an app password, not the normal one)
    SITE_URL        the dashboard address, linked in the email (optional)
Nothing is sent if any of the first five is missing, or if there is nothing new.
"""
import json
import os
import smtplib
import ssl
from email.message import EmailMessage


def settings():
    keys = ("ALERT_EMAILS", "SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD")
    vals = {k: (os.getenv(k) or "").strip() for k in keys}
    missing = [k for k, v in vals.items() if not v]
    return vals, missing


def compose(summary, site_url=None):
    new = summary.get("new", [])
    alerts = [i for i in new if i["level"] == "ALERT"]
    subject = (f"Flood watch: {len(alerts)} ALERT, {len(new) - len(alerts)} WATCH ({summary['run_date']})"
               if alerts else f"Flood watch: {len(new)} new WATCH ({summary['run_date']})")
    lines = [f"Automatic satellite check of {summary['run_date']} found {len(new)} new item(s).", ""]
    for i in sorted(new, key=lambda x: (x["level"] != "ALERT", x["date"])):
        where = f" at {i['lat']}, {i['lon']}" if i.get("lat") is not None else ""
        lines.append(f"- {i['level']}: {i.get('name', i['area'])}, satellite date {i['date']}{where}")
        lines.append(f"  {i['reason']}")
    lines += ["",
              "WATCH = seen once, worth a look. ALERT = confirmed on a later day, or a lake grew 25% and 0.5 ha.",
              "This is an experimental system, not an official warning service."]
    if site_url:
        lines += ["", f"Map and images: {site_url}"]
    return subject, "\n".join(lines)


def send(summary, site_url=None):
    """Returns a short status string; never raises for missing settings."""
    if not summary.get("new"):
        return "nothing new - no email"
    vals, missing = settings()
    if missing:
        return "email not set up (missing " + ", ".join(missing) + ")"
    to = [a.strip() for a in vals["ALERT_EMAILS"].split(",") if a.strip()]
    subject, body = compose(summary, site_url)
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = vals["SMTP_USER"]
    msg["To"] = vals["SMTP_USER"]
    msg["Bcc"] = ", ".join(to)          # recipients don't see each other's addresses
    msg.set_content(body)
    port = int(vals["SMTP_PORT"])
    ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(vals["SMTP_HOST"], port, context=ctx, timeout=60) as s:
            s.login(vals["SMTP_USER"], vals["SMTP_PASSWORD"])
            s.send_message(msg)
    else:
        with smtplib.SMTP(vals["SMTP_HOST"], port, timeout=60) as s:
            s.starttls(context=ctx)
            s.login(vals["SMTP_USER"], vals["SMTP_PASSWORD"])
            s.send_message(msg)
    return f"emailed {len(to)} recipient(s)"


def from_file(path, site_url=None):
    return send(json.loads(open(path, encoding="utf-8").read()), site_url)
