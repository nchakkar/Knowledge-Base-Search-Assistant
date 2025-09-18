import streamlit_authenticator as stauth

# Step 1: Put your plain-text passwords here
passwords = ["admin123", "user123"]

# Step 2: Generate hashes one by one
hashed_pw = [stauth.Hasher.hash(pw) for pw in passwords]

# Step 3: Print them out so you can copy-paste into your config
print("Generated password hashes:")
for pw, h in zip(passwords, hashed_pw):
    print(f"{pw} -> {h}")
