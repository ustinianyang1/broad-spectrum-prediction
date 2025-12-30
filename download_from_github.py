import requests
import os
import time


def download_from_github():
    """
    Download the antimicrobial dataset directly from GitHub.
    """
    print("=" * 80)
    print("DOWNLOADING DATASET FROM GITHUB")
    print("=" * 80)
    
    # GitHub repository information
    repo_owner = "IMI-COMBINE"
    repo_name = "broad_spectrum_prediction"
    branch = "main"
    
    # List of dataset files to download
    dataset_files = [
        "data/processed/combined_bioassay_data.tsv"
    ]
    
    # Create directories if they don't exist
    base_dir = "d:\\python\\人工智能实战\\broad-spectrum-prediction"
    
    for file_path in dataset_files:
        # Create directory structure
        local_path = os.path.join(base_dir, file_path)
        local_dir = os.path.dirname(local_path)
        os.makedirs(local_dir, exist_ok=True)
        
        # GitHub API URL
        api_url = f"https://raw.githubusercontent.com/{repo_owner}/{repo_name}/{branch}/{file_path}"
        
        print(f"\nDownloading: {file_path}")
        print(f"From: {api_url}")
        print(f"To: {local_path}")
        
        try:
            # Send GET request with SSL verification disabled and longer timeout
            response = requests.get(api_url, timeout=60, verify=False)
            response.raise_for_status()  # Raise HTTPError for bad responses
            
            # Write to file
            with open(local_path, 'wb') as f:
                f.write(response.content)
            
            print(f"✓ Successfully downloaded {file_path}")
            print(f"  File size: {os.path.getsize(local_path) / 1024:.2f} KB")
            
            # Small delay to avoid rate limiting
            time.sleep(1)
            
        except requests.exceptions.HTTPError as e:
            print(f"✗ HTTP Error: {e}")
        except requests.exceptions.ConnectionError as e:
            print(f"✗ Connection Error: {e}")
        except requests.exceptions.Timeout as e:
            print(f"✗ Timeout Error: {e}")
        except Exception as e:
            print(f"✗ Unexpected Error: {e}")
    
    print("\n" + "=" * 80)
    print("DOWNLOAD SUMMARY")
    print("=" * 80)
    
    # Check if the main dataset file exists
    main_file = os.path.join(base_dir, "data/processed/combined_bioassay_data.tsv")
    if os.path.exists(main_file):
        print(f"\n✓ Main dataset file found: {main_file}")
        print(f"  Size: {os.path.getsize(main_file) / 1024:.2f} KB")
        print(f"\nYou can now run the main script:")
        print(f"  python antimicrobial_classification.py")
    else:
        print(f"\n✗ Main dataset file not found!")
        print(f"Expected: {main_file}")
        print(f"\nManual download instructions:")
        print(f"1. Go to https://github.com/IMI-COMBINE/broad_spectrum_prediction")
        print(f"2. Navigate to data/processed/")
        print(f"3. Download combined_bioassay_data.tsv")
        print(f"4. Place it in: {os.path.dirname(main_file)}")


if __name__ == "__main__":
    download_from_github()
