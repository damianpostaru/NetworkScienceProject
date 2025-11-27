"""
Data cleaning and preprocessing functions for UFC Network Analysis project.

Handles column selection, renaming, and fighter ID canonicalization.
"""

import re
import pandas as pd
from unidecode import unidecode

# ============================================================================
# COLUMN SELECTION AND RENAMING
# ============================================================================

# Essential columns to keep from raw dataset
KEEP_COLS = [
    # Fight metadata
    'Date',
    'Location',
    'Country',
    'WeightClass',
    'Gender',
    'TitleBout',

    # Fighter info
    'RedFighter',
    'BlueFighter',
    'RedAge',
    'BlueAge',
    'Winner',
    'Finish',
    'FinishRound',
    'TotalFightTimeSecs',

    # Striking stats (Red)
    'RedSigStrikes',
    'RedTotalStrikes',
    'RedTakedowns',
    'RedSubmissionAttempts',
    'RedPasses',
    'RedReversals',

    # Striking stats (Blue)
    'BlueSigStrikes',
    'BlueTotalStrikes',
    'BlueTakedowns',
    'BlueSubmissionAttempts',
    'BluePasses',
    'BlueReversals',

    # Odds and rankings
    'RedOdds',
    'BlueOdds',
    'RedRank',
    'BlueRank',
]

# Mapping from original column names to clean snake_case names
RENAME_MAP = {
    # Fight metadata
    'Date': 'date',
    'Location': 'location',
    'Country': 'country',
    'WeightClass': 'weight_class',
    'Gender': 'gender',
    'TitleBout': 'title_bout',

    # Fighter info
    'RedFighter': 'red_name',
    'BlueFighter': 'blue_name',
    'RedAge': 'red_age',
    'BlueAge': 'blue_age',
    'Winner': 'winner',
    'Finish': 'finish',
    'FinishRound': 'finish_round',
    'TotalFightTimeSecs': 'total_fight_time_secs',

    # Red stats
    'RedSigStrikes': 'red_sig_strikes',
    'RedTotalStrikes': 'red_total_strikes',
    'RedTakedowns': 'red_takedowns',
    'RedSubmissionAttempts': 'red_sub_attempts',
    'RedPasses': 'red_passes',
    'RedReversals': 'red_reversals',

    # Blue stats
    'BlueSigStrikes': 'blue_sig_strikes',
    'BlueTotalStrikes': 'blue_total_strikes',
    'BlueTakedowns': 'blue_takedowns',
    'BlueSubmissionAttempts': 'blue_sub_attempts',
    'BluePasses': 'blue_passes',
    'BlueReversals': 'blue_reversals',

    # Odds and rankings
    'RedOdds': 'red_odds',
    'BlueOdds': 'blue_odds',
    'RedRank': 'red_rank',
    'BlueRank': 'blue_rank',
}


def select_relevant_columns(df):
    """
    Select only relevant columns from the raw dataset.

    Args:
        df: pandas.DataFrame with raw UFC data

    Returns:
        pandas.DataFrame: DataFrame with only KEEP_COLS columns

    Note:
        Will only keep columns that exist in both KEEP_COLS and df.
        Prints a warning for any missing expected columns.
    """
    # Find columns that exist in the dataframe
    available_cols = [col for col in KEEP_COLS if col in df.columns]
    missing_cols = [col for col in KEEP_COLS if col not in df.columns]

    if missing_cols:
        print(f"Warning: {len(missing_cols)} expected columns not found in dataset:")
        for col in missing_cols[:10]:  # Show first 10
            print(f"  - {col}")
        if len(missing_cols) > 10:
            print(f"  ... and {len(missing_cols) - 10} more")

    print(f"\nKeeping {len(available_cols)} out of {len(df.columns)} columns")

    return df[available_cols].copy()


def rename_columns(df):
    """
    Rename columns to clean snake_case format.

    Args:
        df: pandas.DataFrame with original column names

    Returns:
        pandas.DataFrame: DataFrame with renamed columns
    """
    # Only rename columns that exist in both the dataframe and RENAME_MAP
    rename_dict = {k: v for k, v in RENAME_MAP.items() if k in df.columns}

    df_renamed = df.rename(columns=rename_dict)

    print(f"Renamed {len(rename_dict)} columns to snake_case format")

    return df_renamed


# ============================================================================
# FIGHTER ID CANONICALIZATION
# ============================================================================

def canonicalize_name(name):
    """
    Convert fighter name to a canonical ID string.

    Process:
    1. Remove accents/diacritics (José → Jose)
    2. Convert to lowercase
    3. Remove all non-alphanumeric characters

    Args:
        name: Fighter name string

    Returns:
        str: Canonical fighter ID (e.g., "conormcgregor")

    Examples:
        >>> canonicalize_name("Conor McGregor")
        'conormcgregor'
        >>> canonicalize_name("José Aldo")
        'josealdo'
        >>> canonicalize_name("O'Malley, Sean")
        'omalleysean'
    """
    if pd.isna(name):
        return ""

    # Convert to string and remove accents
    s = unidecode(str(name))

    # Convert to lowercase
    s = s.lower()

    # Remove all non-alphanumeric characters
    s = re.sub(r'[^a-z0-9]+', '', s)

    return s


def add_fighter_ids(df):
    """
    Add canonicalized fighter ID columns to the dataframe.

    Args:
        df: pandas.DataFrame with 'red_name' and 'blue_name' columns

    Returns:
        pandas.DataFrame: DataFrame with added 'red_id' and 'blue_id' columns
    """
    df = df.copy()

    df['red_id'] = df['red_name'].apply(canonicalize_name)
    df['blue_id'] = df['blue_name'].apply(canonicalize_name)

    n_red = df['red_id'].nunique()
    n_blue = df['blue_id'].nunique()
    n_total = pd.concat([df['red_id'], df['blue_id']]).nunique()

    print(f"\nFighter IDs created:")
    print(f"  Unique red fighters: {n_red:,}")
    print(f"  Unique blue fighters: {n_blue:,}")
    print(f"  Total unique fighters: {n_total:,}")

    return df


def build_fighters_lookup(df):
    """
    Build a lookup table mapping fighter IDs to fighter names.

    Args:
        df: pandas.DataFrame with 'red_id', 'blue_id', 'red_name', 'blue_name' columns

    Returns:
        pandas.DataFrame: Lookup table with columns ['fighter_id', 'fighter_name']
    """
    # Extract red fighter mappings
    red_fighters = df[['red_id', 'red_name']].rename(
        columns={'red_id': 'fighter_id', 'red_name': 'fighter_name'}
    )

    # Extract blue fighter mappings
    blue_fighters = df[['blue_id', 'blue_name']].rename(
        columns={'blue_id': 'fighter_id', 'blue_name': 'fighter_name'}
    )

    # Combine and deduplicate
    fighters = pd.concat([red_fighters, blue_fighters], ignore_index=True)

    # Keep the most common name for each fighter_id
    # (handles cases where name spelling might vary slightly)
    fighters = fighters.groupby('fighter_id').agg(
        fighter_name=('fighter_name', lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0])
    ).reset_index()

    # Sort by fighter_id
    fighters = fighters.sort_values('fighter_id').reset_index(drop=True)

    print(f"\nFighter lookup table created: {len(fighters):,} fighters")

    return fighters
