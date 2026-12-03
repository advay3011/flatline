"""Bedrock test: send 1 message to a Claude model on Amazon Bedrock.

1. In the Bedrock console, turn on model access for a small, low-cost Claude model.
2. Copy its model ID (or inference profile ID) from the console.
3. From your laptop (after `aws configure`):
       python checks/bedrock_test.py --model-id <paste the ID> --region us-east-1
"""

import argparse

import boto3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="Copy this from the Bedrock console")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()

    client = boto3.client("bedrock-runtime", region_name=args.region)
    reply = client.converse(
        modelId=args.model_id,
        messages=[{"role": "user", "content": [{"text": "Reply with exactly: Flatline is online."}]}],
        inferenceConfig={"maxTokens": 20},
    )
    print(reply["output"]["message"]["content"][0]["text"])
    print("Bedrock works. Save this model ID for Step 9.")


if __name__ == "__main__":
    main()
