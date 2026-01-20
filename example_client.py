"""
Example client script to test the Mistral API endpoints.
"""
import requests
import json


BASE_URL = "http://localhost:8000"


def test_health():
    """Test health endpoint."""
    print("Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()


def test_chat_completion():
    """Test chat completion endpoint."""
    print("Testing chat completion endpoint...")
    payload = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain machine learning in one sentence."}
        ],
        "temperature": 0.7,
        "max_tokens": 100
    }
    
    response = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        json=payload,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Response: {result['response']}")
        print(f"Usage: {result['usage']}")
    else:
        print(f"Error: {response.text}")
    print()


def test_completion():
    """Test text completion endpoint."""
    print("Testing text completion endpoint...")
    payload = {
        "prompt": "The future of artificial intelligence is",
        "temperature": 0.7,
        "max_tokens": 100
    }
    
    response = requests.post(
        f"{BASE_URL}/v1/completions",
        json=payload,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Completion: {result['text']}")
        print(f"Usage: {result['usage']}")
    else:
        print(f"Error: {response.text}")
    print()


if __name__ == "__main__":
    try:
        test_health()
        test_chat_completion()
        test_completion()
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the server.")
        print("Make sure the server is running on http://localhost:8000")
    except Exception as e:
        print(f"Error: {e}")

