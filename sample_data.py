"""
sample_data.py - Seed Data and Naive Bayes Training Corpus for FinSmart AI
Provides:
1. EXPENSE_CATEGORIES: Consistent standardized categories.
2. SEED_EXPENSES: Realistic starter expense transactions for the SQLite database.
3. TRAINING_CORPUS: Diverse, labeled text descriptions for training the Naive Bayes classifier.
"""

# Standard expense categories used across the entire application
EXPENSE_CATEGORIES = [
    "Food & Dining",
    "Groceries",
    "Transportation",
    "Utilities & Bills",
    "Entertainment",
    "Healthcare & Medical",
    "Shopping",
    "Education & Stationery"
]

# Seed expense records (Date, Amount, Category, Description, Source)
SEED_EXPENSES = [
    ("2026-11-01", 350.0, "Food & Dining", "Biryani lunch at Paradise Restaurant", "manual"),
    ("2026-11-02", 1200.0, "Groceries", "Weekly vegetable and milk shopping at Supermarket", "manual"),
    ("2026-11-03", 180.0, "Transportation", "Uber auto ride to college campus", "manual"),
    ("2026-11-05", 799.0, "Utilities & Bills", "Airtel fiber broadband monthly recharge", "manual"),
    ("2026-11-07", 450.0, "Entertainment", "PVR Cinemas movie ticket popcorn", "manual"),
    ("2026-11-08", 220.0, "Healthcare & Medical", "Apollo Pharmacy cold and cough tablets", "manual"),
    ("2026-11-10", 650.0, "Food & Dining", "Domino's Pizza with college group", "manual"),
    ("2026-11-12", 1450.0, "Shopping", "Cotton polo shirt and socks from Trends", "manual"),
    ("2026-11-14", 80.0, "Transportation", "Metro train smart card reload", "manual"),
    ("2026-11-15", 420.0, "Education & Stationery", "VTU textbook photocopies and spiral notebooks", "manual"),
    ("2026-11-16", 520.0, "Groceries", "BigBasket grocery delivery eggs bread fruits", "ocr"),
    ("2026-11-18", 299.0, "Entertainment", "Spotify Premium monthly music subscription", "manual"),
    ("2026-11-19", 1500.0, "Utilities & Bills", "BESCOM electricity bill payment", "manual"),
    ("2026-11-20", 250.0, "Transportation", "Petrol fuel filling 2 liters scooter", "manual")
]

# Training corpus for Multinomial Naive Bayes classifier.
# Each entry is a tuple of (description_text, category).
TRAINING_CORPUS = [
    # Food & Dining
    ("Dinner at McDonald's burger and french fries", "Food & Dining"),
    ("Lunch thali at Udupi veg restaurant", "Food & Dining"),
    ("KFC fried chicken bucket and pepsi", "Food & Dining"),
    ("Chai point tea and samosa snack break", "Food & Dining"),
    ("Starbucks cappuccino coffee and muffin", "Food & Dining"),
    ("Subway chicken teriyaki 6-inch sub", "Food & Dining"),
    ("Swiggy food delivery paneer butter masala naan", "Food & Dining"),
    ("Zomato dinner order biryani and raita", "Food & Dining"),
    ("Café Coffee Day cold coffee and sandwich", "Food & Dining"),
    ("College canteen dosas and filter coffee", "Food & Dining"),
    ("Domino's cheese burst pizza and garlic bread", "Food & Dining"),
    ("Pizza Hut medium pan pizza and choco lava", "Food & Dining"),

    # Groceries
    ("Supermarket purchase pulses rice wheat flour", "Groceries"),
    ("Fresh vegetables tomatoes potatoes onions and spinach", "Groceries"),
    ("Dairy milk curd butter and paneer pack", "Groceries"),
    ("Blinkit instant grocery delivery snacks fruits", "Groceries"),
    ("Zepto grocery delivery cooking oil sugar salt", "Groceries"),
    ("BigBasket monthly household rations and spices", "Groceries"),
    ("Nature's Basket imported cheese and olive oil", "Groceries"),
    ("Local mandi fresh fruits apples bananas oranges", "Groceries"),
    ("Eggs carton brown bread and peanut butter", "Groceries"),
    ("Grocery store biscuits cereals oats noodles", "Groceries"),

    # Transportation
    ("Uber cab ride to railway station", "Transportation"),
    ("Ola auto ride to VTU exam center", "Transportation"),
    ("Namma Metro token card recharge", "Transportation"),
    ("BMTC monthly bus pass renewal", "Transportation"),
    ("Indian Oil petrol bunk fuel 5 liters", "Transportation"),
    ("HP petrol pump diesel filling for car", "Transportation"),
    ("Rapido bike taxi ride to bus stand", "Transportation"),
    ("Fastag highway toll tollgate deduction", "Transportation"),
    ("Airport shuttle bus ticket", "Transportation"),
    ("Parking fee at shopping mall parking lot", "Transportation"),
    ("Train ticket reservation IRCTC sleeper class", "Transportation"),

    # Utilities & Bills
    ("BESCOM domestic electricity monthly power bill", "Utilities & Bills"),
    ("BWSSB water supply utility monthly bill", "Utilities & Bills"),
    ("Airtel fiber broadband wifi internet recharge", "Utilities & Bills"),
    ("Jio prepaid mobile data top up voucher", "Utilities & Bills"),
    ("Tata Play DTH television dish recharge", "Utilities & Bills"),
    ("Indane LPG domestic cooking gas cylinder refill", "Utilities & Bills"),
    ("Piped natural gas PNG monthly bill Adani", "Utilities & Bills"),
    ("Apartment monthly maintenance and society charges", "Utilities & Bills"),

    # Entertainment
    ("PVR Cinemas movie tickets for IMAX 3D show", "Entertainment"),
    ("INOX theater popcorn coke and movie tickets", "Entertainment"),
    ("Netflix 4K Ultra HD monthly streaming subscription", "Entertainment"),
    ("Amazon Prime Video annual subscription renewal", "Entertainment"),
    ("Spotify Premium music subscription plan", "Entertainment"),
    ("BookMyShow comedy show ticket booking", "Entertainment"),
    ("PlayStation Network video game digital download", "Entertainment"),
    ("Amusement park Wonderla entry tickets pass", "Entertainment"),
    ("Bowling alley and arcade game tokens at mall", "Entertainment"),

    # Healthcare & Medical
    ("Apollo Pharmacy prescription medicines and antibiotics", "Healthcare & Medical"),
    ("MedPlus cough syrup paracetamol and vitamin D", "Healthcare & Medical"),
    ("Doctor consultation fee clinic outpatient OPD", "Healthcare & Medical"),
    ("Dental clinic teeth cleaning and cavity filling", "Healthcare & Medical"),
    ("Diagnostic lab blood test CBC lipid profile", "Healthcare & Medical"),
    ("Eye clinic eye checkup vision test prescription glasses", "Healthcare & Medical"),
    ("Bandages antiseptic Dettol and first aid kit", "Healthcare & Medical"),
    ("Health insurance annual premium payment", "Healthcare & Medical"),

    # Shopping
    ("Amazon India order wireless bluetooth earbuds", "Shopping"),
    ("Flipkart sale denim jeans and casual t-shirt", "Shopping"),
    ("Myntra running shoes sports sneakers sneakers", "Shopping"),
    ("Zudio casual cotton shirts and trousers", "Shopping"),
    ("H&M graphic hoodie winter jacket", "Shopping"),
    ("Shoppers Stop perfume and leather belt", "Shopping"),
    ("Decathlon sports gym bag yoga mat water bottle", "Shopping"),
    ("Croma electronics phone charger cable adapter", "Shopping"),

    # Education & Stationery
    ("College semester exam registration fee VTU", "Education & Stationery"),
    ("University tuition fees annual installment", "Education & Stationery"),
    ("Sapna Book House engineering textbook Data Structures", "Education & Stationery"),
    ("Classmate notebooks blue pens ballpoint geometry box", "Education & Stationery"),
    ("Photocopies Xerox lecture notes and project binding", "Education & Stationery"),
    ("Udemy online web development certification course", "Education & Stationery"),
    ("Coursera Machine Learning specialisation course fee", "Education & Stationery"),
    ("College library overdue book fine payment", "Education & Stationery")
]
