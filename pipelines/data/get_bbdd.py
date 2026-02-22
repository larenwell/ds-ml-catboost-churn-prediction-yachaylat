import os
import re
import time
import yaml
import json
import logging
import gspread
import pymysql
import requests
import warnings
import tldextract
import numpy as np
import scipy as sp
import pandas as pd
from tqdm import tqdm
import yfinance as yf
from io import BytesIO
from typing import Tuple
from pydrive.auth import GoogleAuth
from sqlalchemy import create_engine
from pydrive.drive import GoogleDrive
from datetime import datetime, timedelta
from scipy.interpolate import CubicSpline
from googleapiclient.discovery import build
from pipelines.logger.logger import get_logger
from googleapiclient.discovery import Resource
from pandas.errors import SettingWithCopyWarning
from google.auth.transport.requests import Request
from googleapiclient.http import MediaIoBaseDownload
from google.oauth2.service_account import Credentials

warnings.simplefilter(action="ignore", category=SettingWithCopyWarning)

# Logger
log = get_logger(__name__)

# Load configuration
## BBDD credentials
def get_bbdd_credential(credentials_path: str) -> str:
    """
    Return a BBDD connection string.
    """
    if not os.path.exists(credentials_path):
        raise FileNotFoundError(f"BBDD credentials not found: {credentials_path}")

    with open(credentials_path, 'r') as file:
        credentials = yaml.safe_load(file)

    db_connection_string = (
        f"mysql+pymysql://{credentials['yachay_db']['Usuario']}:{credentials['yachay_db']['Password']}@"
        f"{credentials['yachay_db']['IP']}:{credentials['yachay_db']['Puerto MySQL']}/"
        f"{credentials['yachay_db']['DB']}"
    )

    return db_connection_string

## GDrive credentials
def get_drive_service(credentials_path: str) -> Resource:
    """
    Authenticate and return a Google Drive API service instance.
    """
    if not os.path.exists(credentials_path):
        raise FileNotFoundError(f"Google Drive credentials not found: {credentials_path}")

    scopes = [
        "https://www.googleapis.com/auth/drive",
        "https://www.googleapis.com/auth/drive.file",
        "https://www.googleapis.com/auth/spreadsheets"
    ]
    credentials = Credentials.from_service_account_file(credentials_path, scopes=scopes)
    return build("drive", "v3", credentials=credentials)

def get_gdrive_files(folder_id: str, drive_service: Resource, min_date: str):
    """
    Get files from a Google Drive folder and download CSV files.

    Args:
        folder_id (str): Google Drive folder ID.
        drive_service (Resource): Google Drive API service instance.
        min_date (str): Minimum date (YYYY-MM-DD) to filter files.

    Returns:
        dict: Dictionary where keys are file names and values are pandas DataFrames.
    """
    log.info(f"Fetching files from Google Drive folder: {folder_id}, filtering from {min_date}")

    try:
        # Fetch list of files
        results = drive_service.files().list(
            q=f"'{folder_id}' in parents and trashed=false",
            spaces='drive',
            fields="files(id, name, mimeType, createdTime)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True
        ).execute()

        files = results.get('files', [])
        log.info(f"Retrieved {len(files)} files from folder {folder_id}")

        if not files:
            log.warning("No files found in the specified Google Drive folder.")
            return {}

        # Convert to DataFrame and filter by date
        files_df = pd.DataFrame(files)
        files_df['createdTime'] = pd.to_datetime(files_df['createdTime']).dt.date
        min_date = pd.to_datetime(min_date, format='%Y-%m-%d').date()
        files_df = files_df[files_df['createdTime'] >= min_date]

        log.info(f"{len(files_df)} files remain after filtering by date {min_date}")

        dataframes = {}

        # Iterate through files and download CSVs
        for _, row in files_df.iterrows():
            file_id = row['id']
            file_name = row['name']
            mime_type = row['mimeType']

            if not mime_type.endswith("csv"):
                log.warning(f"Skipping non-CSV file: {file_name} (MIME: {mime_type})")
                continue  # Skip non-CSV files

            log.info(f"Downloading {file_name} ({file_id})")

            try:
                request = drive_service.files().get_media(fileId=file_id)
                fh = BytesIO()
                downloader = MediaIoBaseDownload(fh, request)

                done = False
                while not done:
                    status, done = downloader.next_chunk()
                    log.info(f"Downloading {file_name}: {int(status.progress() * 100)}%")

                # Reset the file pointer
                fh.seek(0)

                # Read CSV into a pandas DataFrame
                dataframes[file_name] = pd.read_csv(fh)
                log.info(f"Successfully downloaded and read {file_name}")

            except Exception as e:
                log.error(f"Failed to download or read {file_name}: {e}", exc_info=True)

        return dataframes

    except Exception as e:
        log.error(f"Error fetching files from Google Drive: {e}", exc_info=True)
        return {}

# WHMSC
def run_query(query: str, connection) -> pd.DataFrame:
    """
    Executes a SQL query and returns a pandas DataFrame.
    """
    return pd.read_sql(query, con=connection)

## sql sentences
def extract_hosting_data(connection) -> pd.DataFrame:
    query = """
    SELECT 
        B.date, A.invoiceid, A.userid AS codcliente, A.relid AS codservicio, A.description,
        A.type, A.amount, B.taxrate, B.taxrate2, B.status AS pmt_status,   
        C.orderid, C.domain, C.domainstatus, C.promoid, C.promocount,
        D.code as promocode, D.type as promotype, D.value as promovalue,
        E.currency, F.code as currcode, F.rate as currrate, E.country  
    FROM tblinvoiceitems A
    LEFT JOIN tblinvoices B ON A.invoiceid = B.id AND A.userid = B.userid
    LEFT JOIN tblhosting C ON A.userid = C.userid AND A.relid = C.id
    LEFT JOIN tblpromotions D ON C.promoid = D.id
    LEFT JOIN tblclients E ON A.userid = E.id
    LEFT JOIN tblcurrencies F ON E.currency = F.id
    WHERE B.status='Paid' AND A.type IN ("Hosting","PromoHosting")
    """
    return run_query(query, connection)

def extract_upgrades_data(connection) -> pd.DataFrame:
    query = """
    SELECT 
        B.date, A.invoiceid, A.userid AS codcliente, A.relid AS codservicio, A.description,
        A.type, A.amount, B.taxrate, B.taxrate2, B.status AS pmt_status,   
        C.orderid, C.domain, C.domainstatus, C.promoid, C.promocount,
        D.code as promocode, D.type as promotype, D.value as promovalue,
        E.currency, F.code as currcode, F.rate as currrate, E.country  
    FROM tblinvoiceitems A
    LEFT JOIN tblinvoices B ON A.invoiceid = B.id AND A.userid = B.userid
    LEFT JOIN tblhosting C ON A.userid = C.userid AND A.relid = C.id
    LEFT JOIN tblpromotions D ON C.promoid = D.id
    LEFT JOIN tblclients E ON A.userid = E.id
    LEFT JOIN tblcurrencies F ON E.currency = F.id
    WHERE B.status='Paid' AND A.type IN ("Upgrade")
    """
    return run_query(query, connection)

def extract_not_classified_hosting_data(connection) -> pd.DataFrame:
    """Extract not classified data from the database."""
    query = """
    SELECT 
        B.date, A.invoiceid, A.userid AS codcliente, A.relid AS codservicio, A.description,
        A.type, A.amount, B.taxrate, B.taxrate2, B.status AS pmt_status,   
        C.orderid, C.domain, C.domainstatus, C.promoid, C.promocount,
        D.code as promocode, D.type as promotype, D.value as promovalue,
        E.currency, F.code as currcode, F.rate as currrate, E.country  
    FROM tblinvoiceitems A
    LEFT JOIN tblinvoices B ON A.invoiceid = B.id AND A.userid = B.userid
    LEFT JOIN tblhosting C ON A.userid = C.userid AND A.relid = C.id
    LEFT JOIN tblpromotions D ON C.promoid = D.id
    LEFT JOIN tblclients E ON A.userid = E.id
    LEFT JOIN tblcurrencies F ON E.currency = F.id
    WHERE B.status='Paid' AND A.type IN ("")
    """
    return run_query(query, connection)

def extract_not_classified_domain_data(db_connection) -> pd.DataFrame:
    """Extract not classified data from the database."""
    query = """
    SELECT 
        B.date, A.invoiceid, A.userid AS codcliente, A.relid AS codservicio, A.description,
        A.type, A.amount, B.taxrate, B.taxrate2, B.status AS pmt_status,   
        C.orderid, C.domain, C.status, C.registrar, C.promoid,
        D.code as promocode, D.type as promotype, D.value as promovalue,
        E.currency, F.code as currcode, F.rate as currrate, E.country  
    FROM tblinvoiceitems A
    LEFT JOIN tblinvoices B ON A.invoiceid = B.id AND A.userid = B.userid
    LEFT JOIN tbldomains C ON A.userid = C.userid AND A.relid = C.id
    LEFT JOIN tblpromotions D ON C.promoid = D.id
    LEFT JOIN tblclients E ON A.userid = E.id
    LEFT JOIN tblcurrencies F ON E.currency = F.id
    WHERE B.status='Paid' AND A.type IN ("")
    """
    return run_query(query, db_connection)

def extract_domains_data(connection) -> pd.DataFrame:
    query = """
    SELECT 
        B.date, A.invoiceid, A.userid AS codcliente, A.relid AS codservicio, A.description,
        A.type, A.amount, B.taxrate, B.taxrate2, B.status AS pmt_status,   
        C.orderid, C.domain, C.status, C.registrar, C.promoid,
        D.code as promocode, D.type as promotype, D.value as promovalue,
        E.currency, F.code as currcode, F.rate as currrate, E.country  
    FROM tblinvoiceitems A
    LEFT JOIN tblinvoices B ON A.invoiceid = B.id AND A.userid = B.userid
    LEFT JOIN tbldomains C ON A.userid = C.userid AND A.relid = C.id
    LEFT JOIN tblpromotions D ON C.promoid = D.id
    LEFT JOIN tblclients E ON A.userid = E.id
    LEFT JOIN tblcurrencies F ON E.currency = F.id
    WHERE B.status='Paid' AND A.type IN ("DomainRegister","Domain")
    """
    return run_query(query, connection)

## construct data
### utils
def week_of_month(dt):
    """
    Returns the week of the month for a given date.
    """
    first_day = dt.replace(day=1)
    return (dt.day - 1) // 7 + 1

def process_date_features(data:pd.DataFrame) -> pd.DataFrame:
    """Process date-related features in the data."""
    date_columns = ['date', 'date_u', 'start_date', 'end_date']
    for col in date_columns:
        if col not in data.columns:
            data[col] = pd.to_datetime('today')  # Default to today's date if column is missing

    data[date_columns] = data[date_columns].apply(pd.to_datetime)
    data['invoice_year'] = data['date'].dt.year
    data['invoice_month'] = data['date'].dt.month
    data['duedate_year'] = data['end_date'].dt.year
    data['duedate_month'] = data['end_date'].dt.month
    return data

def filter_and_tag_data(data:pd.DataFrame) -> pd.DataFrame:
    """Filter and tag the data based on certain conditions."""
    if 'status' not in data.columns:
        data['status'] = np.nan  # Default to NaN if status column is missing

    data = data[~data['status'].isna()]
    data = data[~data['status'].isin(['Fraud', 'Pending'])]

    if 'renovacion' not in data.columns:
        data['renovacion'] = 0  # Default to 0 if renovacion column is missing

    data['f_renov'] = np.where(data['renovacion'] > 0, 'renovacion', 'alta')

    if 'final_familia' not in data.columns:
        data['final_familia'] = 'Unknown'  # Default to 'Unknown' if final_familia column is missing

    if 'final_producto' not in data.columns:
        data['final_producto'] = 'Unknown'  # Default to 'Unknown' if final_producto column is missing

    data['final_familia'] = np.where(data['final_familia'] == 'Dominio', data['final_producto'], data['final_familia'])
    data['final_familia'] = data['final_familia'].str.capitalize()

    product_mapping = {
        "Dominio.pe": "Dominio.pe",
        "Hosting web": "Hosting",
        "Dominio.lb": "Dominio.lb",
        "Correo": "Hosting",
        "Dominio.nd": "Dominio.lb",
        "Hosting pro": "Hosting",
        "Creador web": "Hosting",
    }
    data['familia_m'] = data['final_familia'].map(product_mapping)
    data.reset_index(drop=True, inplace=True)
    return data

def add_exchange_rate(data:pd.DataFrame) -> pd.DataFrame:
    """Add USD to PEN exchange rate to the data."""
    if 'date' not in data.columns:
        raise ValueError("Date column is required to add exchange rate.")

    start = f"{data['date'].dt.strftime('%Y-%m').min()}-01"
    tc = yf.download('USDPEN=X', start=start)
    tc = tc.reset_index(drop=False)
    tc['Date'] = pd.to_datetime(tc['Date'])
    tc['year'] = tc.Date.dt.year
    tc['month'] = tc.Date.dt.month
    tc = (
        tc
        .groupby(['year', 'month'])['Close']
        .mean()
        .reset_index(drop=False)
    )
    tc.columns = ['invoice_year', 'invoice_month', 'usdpen']
    data = data.merge(tc, on=['invoice_year', 'invoice_month'], how='left')
    return data

def calculate_final_amount(data:pd.DataFrame) -> pd.DataFrame:
    """Calculate the final amount in PEN."""
    if 'real_amount' not in data.columns:
        data['real_amount'] = 0  # Default to 0 if real_amount column is missing

    if 'amount_u' not in data.columns:
        data['amount_u'] = 0  # Default to 0 if amount_u column is missing

    if 'currcode' not in data.columns:
        data['currcode'] = 'PEN'  # Default to PEN if currcode column is missing

    if 'usdpen' not in data.columns:
        data['usdpen'] = 1  # Default to 1 if usdpen column is missing

    data['final_amount'] = data['real_amount'].fillna(0) + data['amount_u'].fillna(0)
    data['famount_pen'] = np.where(data['currcode'] == 'USD', data['final_amount'] * data['usdpen'], data['final_amount'])
    data['famount_pen_cat'] = np.where(data['currcode'] == 'USD', data['amount'] * data['usdpen'], data['amount'])
    data['famount_pen_notax'] = data['famount_pen']/(1 + data['taxrate']/100)
    data['famount_pen_cat_notax'] = data['famount_pen_cat']/(1 + data['taxrate']/100)
    return data

def correct_status(group):
    """
    modify status column
    """
    last_status = group["status"].iloc[-1]  # Get last available status
    if last_status != "Active":
        group["status"] = ["Active"] * (len(group) - 1) + [last_status]  # Mark all but last as Active
    return group

### hosting + domain
def get_hosting_data(connection:str) -> Tuple[pd.DataFrame, str]:
    """
    build hosting data table
    """
    tabla_a = extract_hosting_data(connection) 
    tabla_b = extract_upgrades_data(connection)
    tabla_c = extract_not_classified_hosting_data(connection)

    # tabla_a: wrangling
    temp = tabla_a.groupby(
        ['date','invoiceid','codcliente','codservicio']
    ).agg(real_amount=('amount','sum')).reset_index(drop=False)
    tabla_a = tabla_a.loc[tabla_a['type']!="PromoHosting",:].merge(temp,how='left',on=['date','invoiceid','codcliente','codservicio'])

    tabla_a['producto'] = (tabla_a['description'].str.split('-| [(]')).apply(lambda x: x[0].strip())
    tabla_a['date'] = pd.to_datetime(tabla_a['date'], format='%Y-%m-%d')
    tabla_a = tabla_a.sort_values(by=['codcliente', 'domain', 'producto', 'date'])

    # tabla_b: wrangling
    temp = pd.DataFrame(
        list(tabla_b['description'].str.split(':| -| [(]|\n| => ')), 
        columns=['action','producto','domain','producto_a','producto_b','start_date','end_date']
    )

    temp['start_date'] = temp['start_date'].str.replace(r'[()]', '', regex=True)
    temp['end_date'] = temp['end_date'].str.replace(r'[()]', '', regex=True)
    tabla_b = pd.concat([temp,tabla_b],axis=1).drop(
        ['action','description','start_date','end_date','type','taxrate','taxrate2','pmt_status',
        'orderid','domainstatus','promoid','promocount','promocode','promotype','promovalue',
        'currency','currcode','currrate','country','codservicio','invoiceid','producto_a'
        ],axis=1).iloc[:,:-1]
    tabla_b['domain'] = tabla_b['domain'].str.strip()
    tabla_b['producto'] = tabla_b['producto'].str.strip()
    tabla_b['producto_b'] = tabla_b['producto_b'].str.strip()
    tabla_b['date'] = pd.to_datetime(tabla_b['date'].apply(lambda x: x.strftime('%Y-%m-%d')), format='%Y-%m-%d')
    tabla_b.rename({'date':'date_u','amount':'sencond_amount'},axis=1, inplace=True)

    # hosting data
    hosting = pd.merge(
        tabla_a,
        tabla_b,
        on=['codcliente', 'domain', 'producto'],
        how='left'
    )
    hosting[['start_date','end_date']] = pd.DataFrame(
        hosting['description'].str.replace('-','/').str.findall(r'(\d{1,2}[-/]\d{1,2}[-/]\d{4})').to_list())
    hosting['start_date'] = pd.to_datetime(hosting['start_date'], format='%d/%m/%Y', errors='coerce')
    hosting.loc[hosting['start_date'].isna(),'start_date'] = hosting.loc[hosting['start_date'].isna(),'date']
    hosting['end_date'] = pd.to_datetime(hosting['end_date'], format='%d/%m/%Y', errors='coerce')
    hosting['flag'] = (hosting['date_u'] < hosting['end_date']) & (hosting['date_u'] >= hosting['start_date'])
    hosting.loc[hosting['flag']==False,['producto_b','date_u','sencond_amount']] = np.NaN
    hosting = hosting.rename({
        'producto_b':'producto_u',
        'sencond_amount':'amount_u'
    },axis=1).drop('flag',axis=1)

    ## complimenting with not classified data
    temp = hosting.groupby(['codcliente','codservicio','producto','domain']).agg(n=('codcliente','count'))
    temp = temp.reset_index(drop=False)
    pattern = '|'.join([re.escape(keyword) for keyword in temp['producto'].unique()])
    tabla_c = tabla_c[tabla_c['description'].str.contains(pattern, case=False, na=False)]
    tabla_c['producto'] = (tabla_c['description'].str.split('-| [(]')).apply(lambda x: x[0].strip())
    tabla_c['domain'] = (tabla_c['description'].str.split(' - |[(]')).apply(lambda x: x[1].strip())
    tabla_c = tabla_c.merge(temp,on=['codcliente','producto','domain'], how='left')
    tabla_c['codservicio'] = np.where(tabla_c['codservicio_y'].isna(),np.NaN,tabla_c['codservicio_y'])
    tabla_c[['start_date','end_date']] = pd.DataFrame(
        tabla_c['description'].str.replace('-','/').str.findall(r'(\d{1,2}[-/]\d{1,2}[-/]\d{4})').to_list())
    tabla_c['start_date'] = pd.to_datetime(tabla_c['start_date'], format='%d/%m/%Y', errors='coerce')
    tabla_c.loc[tabla_c['start_date'].isna(),'start_date'] = tabla_c.loc[tabla_c['start_date'].isna(),'date']
    tabla_c['end_date'] = pd.to_datetime(tabla_c['end_date'], format='%d/%m/%Y', errors='coerce')
    tabla_c['real_amount'] = tabla_c['amount']
    tabla_c = tabla_c[['date', 'invoiceid', 'codcliente', 'codservicio', 'description', 'type',
        'amount', 'taxrate', 'taxrate2', 'pmt_status', 'orderid', 'domain',
        'domainstatus', 'promoid', 'promocount', 'promocode', 'promotype',
        'promovalue', 'currency', 'currcode', 'currrate', 'country',
        'real_amount', 'producto',
        'start_date', 'end_date']]
    
    hosting = pd.concat([hosting,tabla_c]).reset_index(drop=True)
    hosting.rename({'domainstatus':'status'},axis=1,inplace=True)    

    return hosting, pattern    

def get_domain_data(connection:str, pattern) -> pd.DataFrame:
    """
    build hosting data table
    """
    tabla_d = extract_domains_data(connection) 
    tabla_e = extract_not_classified_domain_data(connection)

    # wrangling
    tabla_e = tabla_e[~tabla_e['description'].str.contains(pattern, case=False, na=False)]
    tabla_e['description'] = tabla_e['description'].str.replace(
        r'(Renovar|Registro)\sDominio\s-\s', '', regex=True).str.replace('Descuento Cliente -','').str.strip()
    tabla_e['description_'] = (tabla_e['description'].str.split(' ')).apply(lambda x: x[0])
    tabla_e_a = tabla_e[tabla_e['amount']>0]
    tabla_e_b = tabla_e[tabla_e['amount']<0]
    # add discounts
    tabla_d = tabla_d.merge(tabla_e_b[['invoiceid','amount']],on='invoiceid',how='left')
    tabla_d['real_amount'] = tabla_d['amount_x'].fillna(0) + tabla_d['amount_y'].fillna(0)
    tabla_d.rename({'amount_x':'amount'}, axis=1, inplace=True)
    # map missing codservicios
    temp = tabla_d.groupby(['codcliente','codservicio','domain']).agg(n=('codcliente','count')).reset_index(drop=False)
    tabla_e_a = tabla_e_a.merge(temp, how='left', left_on=['codcliente','description_'], right_on=['codcliente','domain'])
    tabla_e_a.rename({'codservicio_y':'codservicio','description_':'domain'}, axis=1, inplace=True)
    tabla_e_a['real_amount'] = tabla_e_a['amount']
    tabla_e_a = tabla_e_a[[
        'date', 'invoiceid', 'codcliente', 'codservicio', 'description', 'type',
        'amount', 'taxrate', 'taxrate2', 'pmt_status', 'orderid', 'domain',
        'status', 'registrar', 'promoid', 'promocode', 'promotype',
        'promovalue', 'currency', 'currcode', 'currrate', 'country',
        'real_amount'    
    ]]
    tabla_d = pd.concat([tabla_d,tabla_e_a]).reset_index(drop=True)
    tabla_d['producto'] = tabla_d['registrar'].map({'COCCAepp':'dominio.pe','resellerclubrcm':'dominio.lb',None:'dominio.nd'})
    tabla_d[['start_date','end_date']] = pd.DataFrame(
        tabla_d['description'].str.replace('-','/').str.findall(r'(\d{1,2}[-/]\d{1,2}[-/]\d{4})').to_list())
    tabla_d['start_date'] = pd.to_datetime(tabla_d['start_date'], format='%d/%m/%Y', errors='coerce')
    tabla_d.loc[tabla_d['start_date'].isna(),'start_date'] = tabla_d.loc[tabla_d['start_date'].isna(),'date']
    tabla_d['end_date'] = pd.to_datetime(tabla_d['end_date'], format='%d/%m/%Y', errors='coerce')
    domain = tabla_d[[
        'date', 'invoiceid', 'codcliente', 'codservicio', 'description', 'type',
        'amount', 'taxrate', 'taxrate2', 'pmt_status', 'orderid', 'domain',
        'status', 'promoid', 'promocode', 'promotype', 'promovalue', 'currency', 
        'currcode', 'currrate', 'country','real_amount',
        'producto','start_date', 'end_date'
    ]]
    return domain

### Orchestrator
def get_transactions_whmsc(credentials_path='conf/local/credentials.yml') -> pd.DataFrame:
    """
    Orchestrates the workflow to load and process data from the database.
    
    Args:
        credentials_path (str): Path to the credentials YAML file.

    Returns:
        pd.DataFrame: Processed transactions data.
    """   
    log.info("Starting get_transactions_whmsc workflow...")

    #Load database credentials
    try:
        connection = get_bbdd_credential(credentials_path)
        log.info("Database connection established.")
    except Exception as e:
        log.exception("Failed to establish database connection.")
        return pd.DataFrame()

    try:
        hosting, pattern = get_hosting_data(connection)
        domains = get_domain_data(connection, pattern)
        log.info(f"Retrieved {len(hosting)} hosting records and {len(domains)} domain records.")
    except Exception as e:
        log.exception("Error retrieving hosting or domain data.")
        return pd.DataFrame()

    # wrangle
    try:
        data = pd.concat([hosting, domains]).reset_index(drop=True)
        data.sort_values(['codcliente','codservicio','start_date'],ascending=[True,True,True], inplace=True)
        log.info(f"Combined dataset: {data.shape[0]} rows, {data.shape[1]} columns.")
    except Exception as e:
        log.exception("Error combining hosting and domain data.")
        return pd.DataFrame()

    # renewals
    data['renovacion'] = 1
    data['renovacion'] = data.groupby(['codcliente','codservicio'])['renovacion'].transform('cumsum') - 1

    # contract length
    try:
        days_array = (data['end_date'] - data['start_date']).dt.days
        conditions = [
            (days_array <= 31), (days_array <= 370), (days_array <= 740),
            (days_array <= 1105), (days_array <= 1470), (days_array > 1470)
        ]
        categories = ['Monthly', 'Annual', 'Biennial', 'Triannual', 'Quadrennial', 'Quinquennial']
        data['periodo'] = np.select(conditions, categories, default='n.d')
    except Exception as e:
        log.exception("Error in contract length classification.")

    # product family
    product_mapping = {
        'Buzón 10': 'Correo', 'Buzón 5': 'Correo', 'Mi Buzón': 'Correo',
        'Hosti 100': 'Hosting web', 'Hosti 200': 'Hosting web', 'Hosti Plus': 'Hosting web',
        'Hosting Pro 2': 'Hosting pro', 'Hosting Pro 4': 'Hosting pro', 'Hosting Pro 6': 'Hosting pro', 'Hosting Pro 8': 'Hosting pro',
        'Tienda Online': 'Creador web', 'Web Empresarial': 'Creador web', 'Web Personal': 'Creador web'
    }
    data['familia'] = data['producto'].map(product_mapping).fillna('Dominio')

    # top level domain
    try:
        data['tld'] = data['domain'].fillna('').apply(lambda x: tldextract.extract(x).suffix)
    except Exception as e:
        log.exception("Error extracting TLD.")

    # filter columns
    columns = [
        'codcliente', 'codservicio', 'invoiceid', 'orderid', 'familia', 'producto',
        'domain', 'tld', 'date', 'start_date', 'end_date', 'periodo', 'currcode',
        'currrate', 'amount', 'real_amount', 'taxrate', 'taxrate2', 'date_u', 'producto_u',
        'amount_u', 'status', 'country', 'renovacion'
    ]
    data = data[columns]
    
    # cohort assignment
    try:
        data['cohort'] = data.groupby(['codcliente', 'codservicio'])['start_date'].transform('min').dt.strftime('%Y-%m')
    except Exception as e:
        log.exception("Error computing cohort assignment.")

    # date features
    try:
        data['start_year'] = data['start_date'].dt.year
        data['start_month'] = data['start_date'].dt.month
        data['start_day'] = data['start_date'].dt.day
        data['start_day_of_week'] = data['start_date'].dt.dayofweek # Monday=0, Sunday=6
        data['start_week_of_month'] = data['start_date'].apply(week_of_month)
    except Exception as e:
        log.exception("Error processing date features.")

    # format dates
    try:
        for col in ['date', 'start_date', 'end_date']:
            data[col] = pd.to_datetime(data[col].astype(str).str[:10], format='%Y-%m-%d')
    except Exception as e:
        log.exception("Error formatting dates.")

    # filter valid amounts
    data = data[data['amount'] > 0]

    # deduplicate records
    try:
        data.drop_duplicates(
            subset=['codcliente', 'codservicio', 'invoiceid', 'orderid', 'familia', 'producto', 'domain', 'date', 'start_date', 'cohort', 'currcode', 'currrate', 'amount', 'real_amount'],
            keep='first',
            inplace=True
        )
        data.reset_index(drop=True,inplace=True)
        log.info(f"Dataset after deduplication: {data.shape[0]} rows.")
    except Exception as e:
        log.exception("Error removing duplicates.")

    # compute final amounts
    try:
        data['final_amount'] = data['real_amount'].fillna(0) + data['amount_u'].fillna(0)
        data['final_producto'] = np.where(~data['producto_u'].isna(), data['producto_u'], data['producto'])
        data['final_familia'] = data['final_producto'].map(product_mapping).fillna('Dominio')
        data['final_familia'] = np.where(data['final_familia'].isna(),'Dominio',data['final_familia'])
    except Exception as e:
        log.exception("Error computing final amounts.")

    # fetch and merge transactions data
    try:
        trxs = run_query("""
            SELECT userid as codcliente, invoiceid, currency, rate, SUM(amountin) as amountin, SUM(fees) as fees, SUM(amountout) as amountout 
            FROM tblaccounts
            GROUP BY userid, invoiceid, currency, rate
            ;
            """, connection)        
        trxs['balance'] = trxs['amountin'] - trxs['amountout']
        trxs = data.groupby(['codcliente','invoiceid','currcode','currrate']).agg(
            amount = ('amount','sum'),
            real_amount = ('real_amount','sum'),
            final_amount = ('final_amount','sum'),
            n_items = ('codservicio','count')
        ).merge(trxs[['codcliente','invoiceid','rate','amountin','fees','amountout','balance']], on=['codcliente','invoiceid'], how='left')
        trxs[['amount','real_amount','final_amount','amountin','fees','amountout','balance']] = trxs[['amount','real_amount','final_amount','amountin','fees','amountout','balance']].round(2)
        log.info("Merged transactions data successfully.")
    except Exception as e:
        log.exception("Error merging transactions data.")

    # if n_items == 1, balance!=final_amount -> final_amount=balance other final_amount=final_amount
    trxs['flag'] = (trxs['n_items'] == 1) & (trxs['final_amount'] != trxs['balance'])
    trxs = trxs[~trxs['amountin'].isna()]
    data = data.merge(trxs[['codcliente','invoiceid','rate','flag','balance']], on=['codcliente','invoiceid'], how='left')
    data = data[~data['flag'].isna()]
    data['real_amount'] = np.where(data['flag'],data['balance'],data['final_amount'])
    data = data[[
        'codcliente', 'codservicio', 'invoiceid', 'orderid', 'familia','producto', 'final_familia', 'final_producto',
        'domain', 'tld', 'date', 'date_u', 'start_date', 'end_date', 'periodo', 'currcode', 'currrate', 'rate',      
        'amount', 'real_amount', 'amount_u', 'taxrate', 'taxrate2', 'renovacion', 'status', 'country', 'cohort',
        'start_year', 'start_month', 'start_day', 'start_day_of_week', 'start_week_of_month', 
    ]]

    # adding features
    data = process_date_features(data)
    data = filter_and_tag_data(data)
    data = add_exchange_rate(data)
    data = calculate_final_amount(data) 
    data = data.groupby(["codcliente","codservicio"]).apply(correct_status).reset_index(drop=True)
    data['reactivation_time'] = (data['date'] - data['start_date']).dt.days

    log.info(f"Final dataset shape: {data.shape}")
    log.info("get_transactions_whmsc workflow completed successfully.")

    return data