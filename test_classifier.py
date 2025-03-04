"""
Test cases for SMS Spam Classifier
Validates the model with sample messages
"""

from predict import predict_spam


def test_ham_messages():
    """Test with legitimate messages"""
    ham_messages = [
        "Hey, are we still meeting today?",
        "Thanks for calling, I'll get back to you later",
        "Can you please send me the report?",
        "Happy birthday! Have a great day!",
        "I'll be there in 10 minutes"
    ]
    
    print("Testing HAM (Not Spam) messages:")
    for msg in ham_messages:
        result = predict_spam(msg)
        status = "PASS" if result == "Not Spam" else "FAIL"
        print(f"  [{status}] '{msg[:40]}...' -> {result}")


def test_spam_messages():
    """Test with spam messages"""
    spam_messages = [
        "FREE CASH PRIZE! Click here to claim now!",
        "URGENT: Your account has been compromised!",
        "You have WON a lottery! Call now!",
        "Congratulations! You are the 1000th visitor!",
        "Act now! Limited time offer!"
    ]
    
    print("\nTesting SPAM messages:")
    for msg in spam_messages:
        result = predict_spam(msg)
        status = "PASS" if result == "Spam" else "FAIL"
        print(f"  [{status}] '{msg[:40]}...' -> {result}")


def main():
    """Run all tests"""
    print("=" * 60)
    print("SMS SPAM CLASSIFIER - TEST CASES")
    print("=" * 60)
    
    test_ham_messages()
    test_spam_messages()
    
    print("\n" + "=" * 60)
    print("Tests complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
