"""Emails the brief through the local Proton Bridge SMTP on loopback.

Disabled by default (ASK_EMAIL=0). Sending is best effort and never blocks the
conversation: a failed send is recorded on the lead row as a status, so nothing
is silently lost and the studio can still see the lead.
"""

from __future__ import annotations

import logging
import re
import smtplib
import time
from email.message import EmailMessage
from typing import Tuple

from .config import settings
from .voice import clean, EMAIL as EMAIL_LEVEL

log = logging.getLogger("ask.mailer")

_EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s.]+(\.[^@\s.]+)+$")


def valid_email(addr: str) -> bool:
    return bool(addr) and len(addr) <= 254 and bool(_EMAIL_RE.match(addr.strip()))


def send_brief(to_addr: str, brief_md: str) -> Tuple[bool, str]:
    if not settings.email_enabled:
        return False, "disabled"
    if not valid_email(to_addr):
        return False, "invalid_address"

    body = clean(
        "Here is the requirements brief from your conversation on realtimedata.ai.\n\n"
        + brief_md
        + "\n\nIf the open questions are worth an hour, reply to this email and we will "
          "book one.\n\nRealtime Data Solutions\n",
        EMAIL_LEVEL,
    )

    msg = EmailMessage()
    msg["Subject"] = "Your requirements brief"
    msg["From"] = settings.mail_from
    msg["To"] = to_addr.strip()
    if settings.mail_bcc:
        msg["Bcc"] = settings.mail_bcc
    msg.set_content(body)

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20) as s:
            s.ehlo()
            try:
                s.starttls()
                s.ehlo()
            except smtplib.SMTPException:
                pass                      # Bridge on loopback may not offer STARTTLS
            if settings.smtp_user:
                s.login(settings.smtp_user, settings.smtp_pass)
            s.send_message(msg)
        return True, "sent"
    except Exception as e:
        log.warning("brief send failed: %s", type(e).__name__)
        return False, f"failed:{type(e).__name__}"


def send_contact(name: str, email: str, organisation: str, message: str,
                 source: str, reference: str) -> Tuple[bool, str]:
    """Puts one enquiry in front of a person. The lead is stored either way, so a
    dead mail path costs visibility, never the lead itself."""
    if not settings.email_enabled:
        return False, "disabled"
    if not valid_email(email):
        return False, "invalid_address"

    body = clean(
        "A new enquiry came in from the site.\n\n"
        f"Name: {name or 'not given'}\n"
        f"Email: {email}\n"
        f"Organisation: {organisation or 'not given'}\n"
        f"Page: {source}\n"
        f"Reference: {reference}\n\n"
        "What they wrote:\n\n"
        f"{message}\n\n"
        f"Write back to {email}. Proton rewrites the reply address on the way out, "
        "so replying to this message reaches you and not them.\n",
        EMAIL_LEVEL,
    )

    msg = EmailMessage()
    # Reply-To is set for the day this leaves Proton, which rewrites it today.
    # The address is in the subject and the body as well, so the lead is never
    # one header away from being lost.
    msg["Subject"] = f"Enquiry from {name or email} <{email.strip()}>"
    msg["From"] = settings.mail_from
    msg["To"] = settings.studio_email
    msg["Reply-To"] = email.strip()
    msg.set_content(body)

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20) as s:
            s.ehlo()
            try:
                s.starttls()
                s.ehlo()
            except smtplib.SMTPException:
                pass                      # Bridge on loopback may not offer STARTTLS
            if settings.smtp_user:
                s.login(settings.smtp_user, settings.smtp_pass)
            s.send_message(msg)
        return True, "sent"
    except Exception as e:
        log.warning("contact send failed: %s", type(e).__name__)
        return False, f"failed:{type(e).__name__}"
