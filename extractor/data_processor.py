"""
Data processing utilities for electoral roll extraction.

This file contains functions for cleaning, transforming, and formatting
the extracted raw data into structured output.
"""
import pandas as pd
import re
import logging
from typing import Tuple, Optional, Any, List

# Set up logger
logger = logging.getLogger(__name__)

def extract_and_format_name(text: str) -> str:
    """
    Extract and format a name from the given text.

    This function removes any non-alphabetic characters (except spaces) from the input text,
    trims extra spaces, and capitalizes the first letter of each word. The function assumes
    that the name starts after the first word in the input string.

    Args:
        text: The input text containing the name.

    Returns:
        The formatted name, with the first letter of each word capitalized. Returns an empty
        string if the name could not be extracted.
    """
    try:
        if not isinstance(text, str):
            return ""
            
        # Remove any non-alphabetic characters (except space) and extra spaces
        cleaned = re.sub(r'[^a-zA-Z\s]', '', text)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        # Split the string and take all words after the first one (assumed to be "Name")
        parts = cleaned.split(' ')
        if len(parts) > 1:
            name = ' '.join(parts[1:])
            
            # Capitalize the first letter of each word
            name = ' '.join(word.capitalize() for word in name.split())
            
            return name
        
        return ""
    except Exception as e:
        logger.error(f"Error extracting name: {e}")
        return ""
    
    
def extract_name_and_relation(text: str) -> Tuple[str, str]:
    """
    Extract a name and determine the relationship type from the given text.

    This function removes non-alphabetic characters (except spaces) and extra spaces from the
    input text, extracts the name after the keywords "name" or "others," and determines the
    relationship type based on keywords such as "father," "husband," or "others." The name is
    formatted with the first letter of each word capitalized.

    Args:
        text: The input text containing the name and relationship information.

    Returns:
        A tuple containing:
            - name (str): The formatted name with the first letter of each word capitalized.
            - relation (str): A short code representing the relationship type:
              "FTHR" for father, "HSBN" for husband, "OTHR" for others, or an empty string if no
              relationship type is detected.
    """
    try:
        if not isinstance(text, str):
            return "", ""
            
        # Remove any non-alphabetic characters (except space) and extra spaces
        cleaned = re.sub(r'[^a-zA-Z\s]', ' ', text)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip().lower()
        
        # Extract name after relation label (avoid matching "others" inside "mothers")
        name_match = re.search(
            r"\b(?:father|husband|mother|others)(?:\s*s)?(?:\s+name)?\s*(.*)",
            cleaned,
        )
        name = name_match.group(1).strip() if name_match else ''

        # Format name
        name = ' '.join(word.capitalize() for word in name.split())

        # Determine relation type
        if re.search(r'\bfather\b', cleaned):
            relation = "FTHR"
        elif re.search(r'\bhusband\b', cleaned):
            relation = "HSBN"
        elif re.search(r'\bmother', cleaned):
            relation = "MTHR"
        elif re.search(r'\bothers?\b', cleaned):
            relation = "OTHR"
        else:
            relation = ""
        
        return name, relation
    except Exception as e:
        logger.error(f"Error extracting name and relation: {e}")
        return "", ""


def extract_house_number(text: str) -> str:
    """
    Extract the house number from the given text.

    This function removes non-alphanumeric characters (except spaces and hyphens) and extra spaces
    from the input text, and attempts to extract the house number following the phrase "house number."
    If the extracted entry is empty or consists only of a hyphen, it is returned as is.

    Args:
        text: The input text containing the house number information.

    Returns:
        The extracted house number, with leading and trailing spaces or hyphens removed. Returns
        an empty string if no house number is detected.
    """
    try:
        if not isinstance(text, str):
            return ""
            
        # Remove any non-alphanumeric characters (except space and hyphen) and extra spaces
        cleaned = re.sub(r'[^a-zA-Z0-9\s-]', ' ', str(text))
        cleaned = re.sub(r'\s+', ' ', cleaned).strip().lower()
        
        # Try to find the entry after "house number" and any characters
        match = re.search(r'house\s*number.*?[:\s](.*)', cleaned)
        
        if match:
            entry = match.group(1).strip()
            # If entry is empty or just a hyphen, return it as is
            if entry in ['', '-']:
                return entry
            # Otherwise, remove any leading/trailing spaces or hyphens
            return entry.strip(' -')
        
        return ""
    except Exception as e:
        logger.error(f"Error extracting house number: {e}")
        return ""
    
    
def clean_number(value: Any) -> Optional[int]:
    """
    Clean and convert a number from the given value.

    This function converts the input value to a string, removes everything after the first decimal point,
    and removes any non-digit characters. The cleaned value is then converted to an integer. If the cleaned
    value does not contain any digits, the function returns `pd.NA`.

    Args:
        value: The input value containing the number (can be any data type).

    Returns:
        The cleaned and converted integer value, or `pd.NA` if the value does not contain
        any digits.
    """
    try:
        if pd.isna(value):  # Check if the value is NaN
            return pd.NA
        
        # Convert the value to a string
        value_str = str(value)
        
        # Stop at the decimal point (remove everything after the first decimal)
        before_decimal = value_str.split('.')[0]
        
        # Remove any non-digit characters
        cleaned = re.sub(r'\D', '', before_decimal)
        
        # If we have digits, convert to integer
        if cleaned:
            return int(cleaned)
        
        return pd.NA
    except Exception as e:
        logger.error(f"Error cleaning number: {e}")
        return pd.NA
    
    
def extract_age(text: str) -> Optional[int]:
    """
    Extract age from the given text.

    This function searches the input text for a pattern that matches "Age" followed by a separator (e.g., 
    ":", "!", "l", "+") and a numeric value, and returns the extracted age as an integer.

    Args:
        text: The input text containing the age information.

    Returns:
        The extracted age as an integer, or `None` if no age is found.
    """
    try:
        if not isinstance(text, str):
            return None
            
        match = re.search(r'\bAg[ea]\s*[:!l+\-]?\s*(\d+)', text, re.IGNORECASE)
        return int(match.group(1)) if match else None
    except Exception as e:
        logger.error(f"Error extracting age: {e}")
        return None


def extract_gender(text: str) -> Optional[str]:
    """
    Extract gender from the given text.

    This function searches the input text for a pattern that matches "Gender" followed by a separator (e.g., 
    ":", "!", "l", "+") and a gender-related word (e.g., "Male", "Female"). It returns 'M' for male and 'F' 
    for female. If the direct match fails, a more lenient approach is used to search for "ma" or "fe" 
    patterns to determine the gender.

    Args:
        text: The input text containing the gender information.

    Returns:
        The gender as 'M' (male) or 'F' (female), or `None` if no gender is detected.
    """
    try:
        if not isinstance(text, str):
            return None
            
        match = re.search(r'Gen[de]r\s*[:!l+]\s*(\w+)', text, re.IGNORECASE)
        if match:
            gender = match.group(1).lower()
            if re.search(r'ma', gender):
                return 'M'
            elif re.search(r'fe', gender):
                return 'F'

        # If the above doesn't work, try a more lenient approach
        if re.search(r'\bma', text.lower()):
            return 'M'
        elif re.search(r'\bfe', text.lower()):
            return 'F'

        return None
    except Exception as e:
        logger.error(f"Error extracting gender: {e}")
        return None


def fix_epic_part(epic_part: str, is_prefix: bool) -> str:
    """
    Fix common OCR errors in EPIC number parts.
    
    Args:
        epic_part: Part of EPIC to fix (prefix or number part)
        is_prefix: True if this is the prefix part (first 3 chars)
        
    Returns:
        Corrected EPIC part
    """
    if not epic_part:
        return epic_part
        
    if is_prefix:
        # Common prefix corrections
        prefix_corrections = {
            'AZKA': 'AZK4',
            'AZKO': 'AZK0',
            'AZKI': 'AZK1',
            'A2Z2K': 'AZK',
            'A2ZK': 'AZK',
            'AZ2K': 'AZK',
            'CRJO': 'CRJ0',
            'CRJI': 'CRJ1',
            'CR2J': 'CRJ',
            'C2RJ': 'CRJ',
            'CRJ2': 'CRJ',
            'CRU': 'CRJ',
            'TS0': 'TSO',
            '1S0': 'TSO',
            '1SO': 'TSO',
            'ORJ': 'CRJ',
            'CRY': 'CRJ',
            'ORU': 'CRJ',
            'UR0': 'URO'
        }
        
        # First try exact matches
        if epic_part.upper() in prefix_corrections:
            return prefix_corrections[epic_part.upper()]
            
        # Then try pattern matching for AZK or CRJ
        if any(x in epic_part.upper() for x in ['AZK', 'CRJ']):
            # Remove any digits from middle
            clean = ''.join(c for c in epic_part if c.isalpha())
            if 'AZK' in clean:
                return 'AZK'
            if 'CRJ' in clean:
                return 'CRJ'
                
        return epic_part
    else:
        # Number part corrections (common OCR confusions)
        corrections = {
            'O': '0',
            'I': '1',
            'l': '1',
            'Z': '2',
            'A': '4',
            'S': '5',
            'G': '6',
            'T': '7',
            'B': '8'
        }
        
        # Replace similar looking characters
        result = ''
        for c in epic_part:
            if c in corrections:
                result += corrections[c]
            else:
                result += c
                
        return result

def validate_and_fix_epic(epic: str) -> str:
    """
    Validate and fix EPIC number according to rules:
    1. Remove leading numbers
    2. Fix common OCR errors
    3. Ensure format: 3 letters + 7 numbers
    
    Args:
        epic: EPIC number to validate and fix
        
    Returns:
        Corrected EPIC number or empty string if invalid
    """
    if not epic:
        return ''
        
    # Remove any whitespace
    epic = epic.strip()
    
    # Remove leading numbers
    while epic and epic[0].isdigit():
        epic = epic[1:]
        
    if len(epic) < 3:
        return ''
        
    # Split into prefix and number parts
    prefix = epic[:3]
    number_part = epic[3:]
    
    # Fix prefix (first 3 characters)
    fixed_prefix = fix_epic_part(prefix, is_prefix=True)
    
    # Fix number part (rest of characters)
    fixed_number = fix_epic_part(number_part, is_prefix=False)
    
    # Number part must be exactly 7 digits. Do not zero-pad: padding turns a
    # dropped OCR digit into a plausible-looking but wrong EPIC.
    fixed_number = ''.join(c for c in fixed_number if c.isdigit())[:7]
    
    # Combine and validate final result
    result = fixed_prefix + fixed_number
    
    # Final validation: 3 letters + 7 numbers
    if (len(result) == 10 and 
        result[:3].isalpha() and 
        result[3:].isdigit()):
        return result
    return ''


_FIELD_PATTERNS = [
    ("relation", re.compile(r"^\s*(?:Father|Husband|Mother|Others)(?:'?s)?(?:\s*Name)?\b", re.IGNORECASE)),
    ("house", re.compile(r"^\s*House\s*Number\b", re.IGNORECASE)),
    ("age_gender", re.compile(r"^\s*Ag[ea]\b", re.IGNORECASE)),
    ("name", re.compile(r"^\s*Name\b", re.IGNORECASE)),
]


def parse_voter_block(block_text: str) -> dict:
    """Split a multi-line OCR text block into logical fields by header labels."""
    fields = {"name": [], "relation": [], "house": [], "age_gender": []}
    if not isinstance(block_text, str) or not block_text.strip():
        return {k: "" for k in fields}

    current = None
    for raw_line in block_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        matched = next((key for key, pat in _FIELD_PATTERNS if pat.match(line)), None)
        if matched:
            current = matched
        if current:
            fields[current].append(line)

    return {k: " ".join(v) for k, v in fields.items()}


def process_raw_data(df: pd.DataFrame, required_columns: List[str]) -> pd.DataFrame:
    """
    Process the raw extracted data to create a structured DataFrame.
    
    Args:
        df: The input DataFrame containing raw extracted data.
        required_columns: List of columns that must not be all null.
        
    Returns:
        A processed DataFrame with cleaned and structured data.
    """
    try:
        logger.info("Processing raw data...")
        
        # Drop rows where all required columns are NaN
        filtered_df = df.dropna(subset=required_columns, how='all').reset_index(drop=True)
        logger.info(f"Filtered from {len(df)} to {len(filtered_df)} valid entries")
        
        # Build full text block per row (prefer un-truncated full_text when available)
        if 'full_text' in filtered_df.columns:
            full_blocks = filtered_df['full_text'].fillna('').astype(str)
        else:
            line_cols = [c for c in ['line1', 'line2', 'line3', 'line4'] if c in filtered_df.columns]
            full_blocks = filtered_df[line_cols].fillna('').astype(str).agg('\n'.join, axis=1)

        parsed = full_blocks.apply(parse_voter_block)
        name_series = parsed.apply(lambda d: d['name'])
        rel_series = parsed.apply(lambda d: d['relation'])
        house_series = parsed.apply(lambda d: d['house'])
        age_gender_series = parsed.apply(lambda d: d['age_gender'])

        # Extract structured data
        processed_df = pd.DataFrame()
        
        # Extract EPIC No from top_right_text
        raw_epic = (
            filtered_df['top_right_text']
            .fillna('')
            .astype(str)
            .str.upper()
            .str.replace(r'[^A-Z0-9]', '', regex=True)
        )
        # Use the validated/corrected EPIC; if it can't be validated keep the raw
        # OCR text (so the row can be reviewed) rather than blanking it.
        validated = raw_epic.apply(validate_and_fix_epic)
        processed_df['EPIC No'] = validated.where(validated != '', raw_epic)
        # Flag (but keep) EPICs that failed validation so they can be reviewed
        processed_df['Flags'] = validated.apply(lambda v: '' if v else 'EPIC')
        
        # Extract and format voter name
        processed_df['Voter Full Name'] = name_series.apply(extract_and_format_name)
        
        # Extract relative's name and relation type
        processed_df['Relative\'s Name'], processed_df['Relation Type'] = zip(
            *rel_series.apply(extract_name_and_relation)
        )
        
        # Extract house number
        processed_df['House No'] = house_series.apply(extract_house_number)
        
        # Clean and convert part number
        processed_df['Part S.No'] = filtered_df['number'].apply(clean_number)
        
        # Extract age and gender from age_gender section (fall back to full block if needed)
        processed_df['Age'] = age_gender_series.apply(extract_age)
        missing_age = processed_df['Age'].isna()
        if missing_age.any():
            processed_df.loc[missing_age, 'Age'] = full_blocks[missing_age].apply(extract_age)

        processed_df['Gender'] = age_gender_series.apply(extract_gender)
        missing_gender = processed_df['Gender'].isna()
        if missing_gender.any():
            processed_df.loc[missing_gender, 'Gender'] = full_blocks[missing_gender].apply(extract_gender)
        
        # Sort by part number
        processed_df = processed_df.sort_values(by='Part S.No', ascending=True)
        
        # Add metadata columns if needed
        if 'page' in filtered_df.columns:
            processed_df['Page'] = filtered_df['page']
            
        if 'box' in filtered_df.columns:
            processed_df['Box'] = filtered_df['box']
        
        logger.info(f"Processed data contains {len(processed_df)} rows")
        return processed_df
        
    except Exception as e:
        logger.error(f"Error processing raw data: {e}")
        raise
