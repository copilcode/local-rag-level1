import imaplib
import email
from email import policy
from email.parser import BytesParser
from datetime import datetime
import os
import re
import argparse
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from typing import List, Optional, Tuple

load_dotenv()


class EmailTextProcessor:
    @staticmethod
    def clean_and_chunk_content(text: str, max_length: int = 1000) -> List[str]:
        text = text.encode('ascii', 'ignore').decode('ascii')
        
        text = re.sub(r'\s*(?:>\s*){2,}', ' ', text)
        text = re.sub(r'-{3,}', ' ', text)
        text = re.sub(r'_{3,}', ' ', text)
        text = re.sub(r'\s{2,}', ' ', text)
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'\s+', ' ', text).strip()

        sentences = re.split(r'(?<=[.!?]) +', text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 < max_length:
                current_chunk += (sentence + " ").strip()
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk)
        return chunks

    @staticmethod
    def extract_text_from_html(html_content: str) -> str:
        soup = BeautifulSoup(html_content, 'lxml')
        return soup.get_text()


class EmailMessageParser:
    def __init__(self, text_processor: EmailTextProcessor):
        self.text_processor = text_processor

    def parse_email_content(self, email_bytes: bytes, email_identifier: str) -> str:
        message = BytesParser(policy=policy.default).parsebytes(email_bytes)
        extracted_text = ""

        if message.is_multipart():
            for part in message.walk():
                if part.get_content_type() == 'text/plain':
                    extracted_text += part.get_payload(decode=True).decode(
                        part.get_content_charset('utf-8')
                    )
                elif part.get_content_type() == 'text/html':
                    html_payload = part.get_payload(decode=True).decode(
                        part.get_content_charset('utf-8')
                    )
                    extracted_text += self.text_processor.extract_text_from_html(html_payload)
        else:
            if message.get_content_type() == 'text/plain':
                extracted_text = message.get_payload(decode=True).decode(
                    message.get_content_charset('utf-8')
                )
            elif message.get_content_type() == 'text/html':
                html_payload = message.get_payload(decode=True).decode(
                    message.get_content_charset('utf-8')
                )
                extracted_text = self.text_processor.extract_text_from_html(html_payload)

        return extracted_text

    def save_processed_content(self, email_bytes: bytes, email_identifier: str, storage_path: str) -> None:
        content = self.parse_email_content(email_bytes, email_identifier)
        chunks = self.text_processor.clean_and_chunk_content(content)
        
        with open(storage_path, "a", encoding="utf-8") as storage_file:
            for chunk in chunks:
                storage_file.write(chunk.strip() + "\n")


class EmailServiceConnector:
    def __init__(self, message_parser: EmailMessageParser):
        self.message_parser = message_parser

    def search_and_download_emails(
        self, 
        imap_client: imaplib.IMAP4_SSL, 
        service_name: str, 
        search_term: str, 
        start_date: Optional[str], 
        end_date: Optional[str],
        storage_path: str
    ) -> None:
        search_criteria = 'ALL'
        
        if start_date and end_date:
            search_criteria = f'(SINCE "{start_date}" BEFORE "{end_date}")'
        if search_term:
            search_criteria += f' BODY "{search_term}"'

        print(f"📧 Searching {service_name} with criteria: {search_criteria}")
        
        try:
            search_type, message_data = imap_client.search(None, search_criteria)
            if search_type == 'OK':
                email_ids = message_data[0].split()
                print(f"✅ Found {len(email_ids)} emails in {service_name}")

                for message_id in email_ids:
                    fetch_type, email_data = imap_client.fetch(message_id, '(RFC822)')
                    if fetch_type == 'OK':
                        email_identifier = message_id.decode('utf-8')
                        print(f"⬇️ Processing email ID: {email_identifier} from {service_name}")
                        self.message_parser.save_processed_content(
                            email_data[0][1], email_identifier, storage_path
                        )
                    else:
                        print(f"❌ Failed to fetch email ID: {message_id.decode('utf-8')}")
            else:
                print(f"❌ No emails found matching criteria in {service_name}")
        except Exception as e:
            print(f"❌ Error searching {service_name}: {str(e)}")


class UnifiedEmailCollector:
    def __init__(self, storage_path: str = "data/knowledge_base.txt"):
        self.text_processor = EmailTextProcessor()
        self.message_parser = EmailMessageParser(self.text_processor)
        self.service_connector = EmailServiceConnector(self.message_parser)
        self.storage_path = storage_path

    def collect_from_gmail(
        self, 
        username: str, 
        password: str, 
        search_keyword: str = "", 
        start_date: Optional[str] = None, 
        end_date: Optional[str] = None
    ) -> None:
        try:
            gmail_client = imaplib.IMAP4_SSL('imap.gmail.com')
            gmail_client.login(username, password)
            gmail_client.select('inbox')
            
            self.service_connector.search_and_download_emails(
                gmail_client, "Gmail", search_keyword, start_date, end_date, self.storage_path
            )
            
            gmail_client.logout()
            print("✅ Gmail collection completed")
        except Exception as e:
            print(f"❌ Gmail collection failed: {str(e)}")

    def collect_from_outlook(
        self, 
        username: str, 
        password: str, 
        search_keyword: str = "", 
        start_date: Optional[str] = None, 
        end_date: Optional[str] = None
    ) -> None:
        try:
            outlook_client = imaplib.IMAP4_SSL('imap-mail.outlook.com')
            outlook_client.login(username, password)
            outlook_client.select('inbox')
            
            self.service_connector.search_and_download_emails(
                outlook_client, "Outlook", search_keyword, start_date, end_date, self.storage_path
            )
            
            outlook_client.logout()
            print("✅ Outlook collection completed")
        except Exception as e:
            print(f"❌ Outlook collection failed: {str(e)}")

    def collect_from_environment_credentials(
        self, 
        search_keyword: str = "", 
        start_date: Optional[str] = None, 
        end_date: Optional[str] = None
    ) -> None:
        gmail_user = os.getenv('GMAIL_USERNAME')
        gmail_pass = os.getenv('GMAIL_PASSWORD')
        outlook_user = os.getenv('OUTLOOK_USERNAME')
        outlook_pass = os.getenv('OUTLOOK_PASSWORD')

        if gmail_user and gmail_pass:
            print("🔐 Collecting from Gmail using environment credentials...")
            self.collect_from_gmail(gmail_user, gmail_pass, search_keyword, start_date, end_date)

        if outlook_user and outlook_pass:
            print("🔐 Collecting from Outlook using environment credentials...")
            self.collect_from_outlook(outlook_user, outlook_pass, search_keyword, start_date, end_date)


def parse_date_string(date_str: str) -> str:
    try:
        return datetime.strptime(date_str, "%d.%m.%Y").strftime("%d-%b-%Y")
    except ValueError as e:
        raise ValueError(f"Invalid date format. Please use DD.MM.YYYY format. Details: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Collect and process emails from Gmail and Outlook accounts"
    )
    parser.add_argument("--keyword", help="Search keyword for email bodies", default="")
    parser.add_argument("--startdate", help="Start date in DD.MM.YYYY format", required=False)
    parser.add_argument("--enddate", help="End date in DD.MM.YYYY format", required=False)
    
    args = parser.parse_args()

    start_date = None
    end_date = None

    if args.startdate and args.enddate:
        try:
            start_date = parse_date_string(args.startdate)
            end_date = parse_date_string(args.enddate)
        except ValueError as e:
            print(f"❌ {e}")
            return
    elif args.startdate or args.enddate:
        print("❌ Both start date and end date must be provided together")
        return

    collector = UnifiedEmailCollector()
    collector.collect_from_environment_credentials(args.keyword, start_date, end_date)
    print("🎉 Email collection process completed!")


if __name__ == "__main__":
    main()