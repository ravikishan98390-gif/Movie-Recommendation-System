"""A curated catalogue of real films.

Why this exists
---------------
The offline pipeline prefers MovieLens. When the download is unavailable the
system still needs a catalogue to train on, and a catalogue of invented titles
("The Crimson Cartographer") makes the interface look like a mock-up and makes
poster lookup impossible.

So the fallback catalogue is made of *real* films: the MCU, the DC and Star Wars
tentpoles, Pixar, and a spread of well-regarded drama, horror, animation and
world cinema. Only the **ratings** are synthetic - they are drawn from a latent
factor model in :mod:`src.ingest`, seeded by the ``regard`` column below so a
film the world likes ends up with a high average here too.

Each entry is ``(title, year, genres, wikipedia_slug, regard)``:

title
    Display title, without the year.
genres
    Pipe-separated, using the MovieLens genre vocabulary.
wikipedia_slug
    Article title on the English Wikipedia. Used as the *fast path* for poster
    lookup in the browser; if a slug is stale the client falls back to the
    Wikipedia search API and then to a generated tile, so a wrong slug degrades
    quietly rather than breaking the grid.
regard
    Approximate audience regard on a 10-point scale. Only used to bias the
    generated ratings; nothing in the models reads it.
"""

from __future__ import annotations

CatalogueEntry = tuple[str, int, str, str, float]

CATALOGUE: tuple[CatalogueEntry, ...] = (
    # ------------------------------------------------------------------ Marvel
    ("Iron Man", 2008, "Action|Adventure|Sci-Fi", "Iron_Man_(2008_film)", 7.9),
    ("The Incredible Hulk", 2008, "Action|Adventure|Sci-Fi", "The_Incredible_Hulk_(film)", 6.6),
    ("Iron Man 2", 2010, "Action|Adventure|Sci-Fi", "Iron_Man_2", 6.9),
    ("Thor", 2011, "Action|Adventure|Fantasy", "Thor_(film)", 7.0),
    ("Captain America: The First Avenger", 2011, "Action|Adventure|Sci-Fi|War", "Captain_America:_The_First_Avenger", 6.9),
    ("The Avengers", 2012, "Action|Adventure|Sci-Fi", "The_Avengers_(2012_film)", 8.0),
    ("Iron Man 3", 2013, "Action|Adventure|Sci-Fi", "Iron_Man_3", 7.1),
    ("Thor: The Dark World", 2013, "Action|Adventure|Fantasy", "Thor:_The_Dark_World", 6.8),
    ("Captain America: The Winter Soldier", 2014, "Action|Adventure|Sci-Fi|Thriller", "Captain_America:_The_Winter_Soldier", 7.7),
    ("Guardians of the Galaxy", 2014, "Action|Adventure|Comedy|Sci-Fi", "Guardians_of_the_Galaxy_(film)", 8.0),
    ("Avengers: Age of Ultron", 2015, "Action|Adventure|Sci-Fi", "Avengers:_Age_of_Ultron", 7.3),
    ("Ant-Man", 2015, "Action|Adventure|Comedy|Sci-Fi", "Ant-Man_(film)", 7.3),
    ("Captain America: Civil War", 2016, "Action|Adventure|Sci-Fi", "Captain_America:_Civil_War", 7.8),
    ("Doctor Strange", 2016, "Action|Adventure|Fantasy", "Doctor_Strange_(2016_film)", 7.5),
    ("Guardians of the Galaxy Vol. 2", 2017, "Action|Adventure|Comedy|Sci-Fi", "Guardians_of_the_Galaxy_Vol._2", 7.6),
    ("Spider-Man: Homecoming", 2017, "Action|Adventure|Comedy|Sci-Fi", "Spider-Man:_Homecoming", 7.4),
    ("Thor: Ragnarok", 2017, "Action|Adventure|Comedy|Fantasy", "Thor:_Ragnarok", 7.9),
    ("Black Panther", 2018, "Action|Adventure|Sci-Fi", "Black_Panther_(film)", 7.3),
    ("Avengers: Infinity War", 2018, "Action|Adventure|Sci-Fi", "Avengers:_Infinity_War", 8.4),
    ("Ant-Man and the Wasp", 2018, "Action|Adventure|Comedy|Sci-Fi", "Ant-Man_and_the_Wasp", 7.0),
    ("Captain Marvel", 2019, "Action|Adventure|Sci-Fi", "Captain_Marvel_(film)", 6.8),
    ("Avengers: Endgame", 2019, "Action|Adventure|Drama|Sci-Fi", "Avengers:_Endgame", 8.4),
    ("Spider-Man: Far From Home", 2019, "Action|Adventure|Comedy|Sci-Fi", "Spider-Man:_Far_From_Home", 7.4),
    ("Shang-Chi and the Legend of the Ten Rings", 2021, "Action|Adventure|Fantasy", "Shang-Chi_and_the_Legend_of_the_Ten_Rings", 7.4),
    ("Eternals", 2021, "Action|Adventure|Fantasy|Sci-Fi", "Eternals_(film)", 6.3),
    ("Spider-Man: No Way Home", 2021, "Action|Adventure|Fantasy|Sci-Fi", "Spider-Man:_No_Way_Home", 8.2),
    ("Doctor Strange in the Multiverse of Madness", 2022, "Action|Adventure|Fantasy|Horror", "Doctor_Strange_in_the_Multiverse_of_Madness", 6.9),
    ("Thor: Love and Thunder", 2022, "Action|Adventure|Comedy|Fantasy", "Thor:_Love_and_Thunder", 6.2),
    ("Black Panther: Wakanda Forever", 2022, "Action|Adventure|Drama|Sci-Fi", "Black_Panther:_Wakanda_Forever", 6.7),
    ("Guardians of the Galaxy Vol. 3", 2023, "Action|Adventure|Comedy|Sci-Fi", "Guardians_of_the_Galaxy_Vol._3", 7.9),
    ("Deadpool", 2016, "Action|Adventure|Comedy", "Deadpool_(film)", 8.0),
    ("Deadpool 2", 2018, "Action|Adventure|Comedy", "Deadpool_2", 7.6),
    ("Logan", 2017, "Action|Drama|Sci-Fi", "Logan_(film)", 8.1),
    ("X-Men", 2000, "Action|Adventure|Sci-Fi", "X-Men_(film)", 7.3),
    ("X-Men: Days of Future Past", 2014, "Action|Adventure|Sci-Fi", "X-Men:_Days_of_Future_Past", 7.9),
    ("Spider-Man", 2002, "Action|Adventure|Sci-Fi", "Spider-Man_(2002_film)", 7.4),
    ("Spider-Man 2", 2004, "Action|Adventure|Sci-Fi", "Spider-Man_2", 7.5),
    ("Spider-Man: Into the Spider-Verse", 2018, "Action|Adventure|Animation|Sci-Fi", "Spider-Man:_Into_the_Spider-Verse", 8.4),
    ("Spider-Man: Across the Spider-Verse", 2023, "Action|Adventure|Animation|Sci-Fi", "Spider-Man:_Across_the_Spider-Verse", 8.5),

    # ---------------------------------------------------------------------- DC
    ("Batman Begins", 2005, "Action|Crime|Drama", "Batman_Begins", 8.2),
    ("The Dark Knight", 2008, "Action|Crime|Drama|Thriller", "The_Dark_Knight", 9.0),
    ("The Dark Knight Rises", 2012, "Action|Crime|Drama|Thriller", "The_Dark_Knight_Rises", 8.4),
    ("Man of Steel", 2013, "Action|Adventure|Sci-Fi", "Man_of_Steel_(film)", 7.0),
    ("Wonder Woman", 2017, "Action|Adventure|Fantasy|War", "Wonder_Woman_(2017_film)", 7.3),
    ("Aquaman", 2018, "Action|Adventure|Fantasy", "Aquaman_(film)", 6.8),
    ("Joker", 2019, "Crime|Drama|Thriller", "Joker_(2019_film)", 8.3),
    ("The Batman", 2022, "Action|Crime|Drama|Mystery", "The_Batman_(film)", 7.8),

    # -------------------------------------------------------------- Star Wars
    ("Star Wars", 1977, "Action|Adventure|Fantasy|Sci-Fi", "Star_Wars_(film)", 8.6),
    ("The Empire Strikes Back", 1980, "Action|Adventure|Fantasy|Sci-Fi", "The_Empire_Strikes_Back", 8.7),
    ("Return of the Jedi", 1983, "Action|Adventure|Fantasy|Sci-Fi", "Return_of_the_Jedi", 8.3),
    ("Star Wars: The Force Awakens", 2015, "Action|Adventure|Fantasy|Sci-Fi", "Star_Wars:_The_Force_Awakens", 7.8),
    ("Rogue One", 2016, "Action|Adventure|Sci-Fi|War", "Rogue_One", 7.8),

    # -------------------------------------------------------- Fantasy epics
    ("The Lord of the Rings: The Fellowship of the Ring", 2001, "Adventure|Drama|Fantasy", "The_Lord_of_the_Rings:_The_Fellowship_of_the_Ring", 8.9),
    ("The Lord of the Rings: The Two Towers", 2002, "Adventure|Drama|Fantasy", "The_Lord_of_the_Rings:_The_Two_Towers", 8.8),
    ("The Lord of the Rings: The Return of the King", 2003, "Adventure|Drama|Fantasy", "The_Lord_of_the_Rings:_The_Return_of_the_King", 9.0),
    ("The Hobbit: An Unexpected Journey", 2012, "Adventure|Fantasy", "The_Hobbit:_An_Unexpected_Journey", 7.8),
    ("Harry Potter and the Philosopher's Stone", 2001, "Adventure|Children|Fantasy", "Harry_Potter_and_the_Philosopher's_Stone_(film)", 7.7),
    ("Harry Potter and the Prisoner of Azkaban", 2004, "Adventure|Children|Fantasy|Mystery", "Harry_Potter_and_the_Prisoner_of_Azkaban_(film)", 7.9),

    # ------------------------------------------------------- Science fiction
    ("Blade Runner", 1982, "Drama|Sci-Fi|Thriller", "Blade_Runner", 8.1),
    ("Blade Runner 2049", 2017, "Drama|Mystery|Sci-Fi", "Blade_Runner_2049", 8.0),
    ("The Matrix", 1999, "Action|Sci-Fi|Thriller", "The_Matrix", 8.7),
    ("The Matrix Reloaded", 2003, "Action|Sci-Fi|Thriller", "The_Matrix_Reloaded", 7.2),
    ("Inception", 2010, "Action|Mystery|Sci-Fi|Thriller", "Inception", 8.8),
    ("Interstellar", 2014, "Adventure|Drama|Sci-Fi", "Interstellar_(film)", 8.7),
    ("Tenet", 2020, "Action|Sci-Fi|Thriller", "Tenet_(film)", 7.3),
    ("Arrival", 2016, "Drama|Mystery|Sci-Fi", "Arrival_(film)", 7.9),
    ("Ex Machina", 2014, "Drama|Mystery|Sci-Fi|Thriller", "Ex_Machina_(film)", 7.7),
    ("Dune", 2021, "Adventure|Drama|Sci-Fi", "Dune_(2021_film)", 8.0),
    ("Dune: Part Two", 2024, "Adventure|Drama|Sci-Fi", "Dune:_Part_Two", 8.5),
    ("The Martian", 2015, "Adventure|Comedy|Drama|Sci-Fi", "The_Martian_(film)", 8.0),
    ("Gravity", 2013, "Drama|Sci-Fi|Thriller", "Gravity_(2013_film)", 7.7),
    ("District 9", 2009, "Action|Sci-Fi|Thriller", "District_9", 7.9),
    ("Edge of Tomorrow", 2014, "Action|Adventure|Sci-Fi", "Edge_of_Tomorrow", 7.9),
    ("Mad Max: Fury Road", 2015, "Action|Adventure|Sci-Fi|Thriller", "Mad_Max:_Fury_Road", 8.1),
    ("Avatar", 2009, "Action|Adventure|Fantasy|Sci-Fi", "Avatar_(2009_film)", 7.9),
    ("The Terminator", 1984, "Action|Sci-Fi|Thriller", "The_Terminator", 8.1),
    ("Terminator 2: Judgment Day", 1991, "Action|Sci-Fi|Thriller", "Terminator_2:_Judgment_Day", 8.6),
    ("Alien", 1979, "Horror|Sci-Fi|Thriller", "Alien_(film)", 8.5),
    ("Aliens", 1986, "Action|Horror|Sci-Fi|Thriller", "Aliens_(film)", 8.4),
    ("E.T. the Extra-Terrestrial", 1982, "Adventure|Children|Sci-Fi", "E.T._the_Extra-Terrestrial", 7.9),
    ("Back to the Future", 1985, "Adventure|Comedy|Sci-Fi", "Back_to_the_Future", 8.5),
    ("Jurassic Park", 1993, "Adventure|Sci-Fi|Thriller", "Jurassic_Park_(film)", 8.2),
    ("Everything Everywhere All at Once", 2022, "Action|Adventure|Comedy|Sci-Fi", "Everything_Everywhere_All_at_Once", 7.8),

    # ------------------------------------------------------- Crime and drama
    ("The Godfather", 1972, "Crime|Drama", "The_Godfather", 9.2),
    ("The Godfather Part II", 1974, "Crime|Drama", "The_Godfather_Part_II", 9.0),
    ("Pulp Fiction", 1994, "Crime|Drama|Thriller", "Pulp_Fiction", 8.9),
    ("Goodfellas", 1990, "Crime|Drama", "Goodfellas", 8.7),
    ("The Shawshank Redemption", 1994, "Drama", "The_Shawshank_Redemption", 9.3),
    ("Fight Club", 1999, "Drama|Thriller", "Fight_Club", 8.8),
    ("Se7en", 1995, "Crime|Mystery|Thriller", "Se7en", 8.6),
    ("The Departed", 2006, "Crime|Drama|Thriller", "The_Departed", 8.5),
    ("The Silence of the Lambs", 1991, "Crime|Horror|Thriller", "The_Silence_of_the_Lambs_(film)", 8.6),
    ("No Country for Old Men", 2007, "Crime|Drama|Thriller", "No_Country_for_Old_Men", 8.2),
    ("Heat", 1995, "Action|Crime|Drama|Thriller", "Heat_(1995_film)", 8.3),
    ("The Usual Suspects", 1995, "Crime|Mystery|Thriller", "The_Usual_Suspects", 8.5),
    ("Memento", 2000, "Mystery|Thriller", "Memento_(film)", 8.4),
    ("The Prestige", 2006, "Drama|Mystery|Thriller", "The_Prestige_(film)", 8.5),
    ("Parasite", 2019, "Comedy|Drama|Thriller", "Parasite_(2019_film)", 8.5),
    ("Oldboy", 2003, "Action|Drama|Mystery|Thriller", "Oldboy_(2003_film)", 8.3),
    ("Whiplash", 2014, "Drama|Musical", "Whiplash_(2014_film)", 8.5),
    ("The Social Network", 2010, "Drama", "The_Social_Network", 7.8),
    ("The Wolf of Wall Street", 2013, "Comedy|Crime|Drama", "The_Wolf_of_Wall_Street_(2013_film)", 8.2),
    ("Django Unchained", 2012, "Drama|Western", "Django_Unchained", 8.5),
    ("Inglourious Basterds", 2009, "Adventure|Drama|War", "Inglourious_Basterds", 8.4),
    ("Once Upon a Time in Hollywood", 2019, "Comedy|Drama", "Once_Upon_a_Time_in_Hollywood", 7.6),
    ("Forrest Gump", 1994, "Comedy|Drama|Romance", "Forrest_Gump", 8.8),
    ("Schindler's List", 1993, "Drama|War", "Schindler's_List", 9.0),
    ("Saving Private Ryan", 1998, "Action|Drama|War", "Saving_Private_Ryan", 8.6),
    ("Gladiator", 2000, "Action|Adventure|Drama", "Gladiator_(2000_film)", 8.5),
    ("Titanic", 1997, "Drama|Romance", "Titanic_(1997_film)", 7.9),
    ("Casablanca", 1942, "Drama|Romance|War", "Casablanca_(film)", 8.5),
    ("12 Angry Men", 1957, "Crime|Drama", "12_Angry_Men_(1957_film)", 9.0),
    ("The Green Mile", 1999, "Crime|Drama|Fantasy", "The_Green_Mile_(film)", 8.6),
    ("Oppenheimer", 2023, "Drama|War", "Oppenheimer_(film)", 8.3),
    ("1917", 2019, "Drama|War", "1917_(2019_film)", 8.2),
    ("Dunkirk", 2017, "Action|Drama|War", "Dunkirk_(2017_film)", 7.8),
    ("Slumdog Millionaire", 2008, "Drama|Romance", "Slumdog_Millionaire", 8.0),
    ("3 Idiots", 2009, "Comedy|Drama", "3_Idiots", 8.4),
    ("Dangal", 2016, "Drama", "Dangal_(film)", 8.3),

    # -------------------------------------------------------------- Animation
    ("Toy Story", 1995, "Adventure|Animation|Children|Comedy", "Toy_Story", 8.3),
    ("Toy Story 3", 2010, "Adventure|Animation|Children|Comedy", "Toy_Story_3", 8.3),
    ("Finding Nemo", 2003, "Adventure|Animation|Children|Comedy", "Finding_Nemo", 8.2),
    ("The Incredibles", 2004, "Action|Adventure|Animation|Children", "The_Incredibles", 8.0),
    ("Monsters, Inc.", 2001, "Adventure|Animation|Children|Comedy", "Monsters,_Inc.", 8.1),
    ("Ratatouille", 2007, "Animation|Children|Comedy", "Ratatouille_(film)", 8.1),
    ("WALL-E", 2008, "Adventure|Animation|Children|Sci-Fi", "WALL-E", 8.4),
    ("Up", 2009, "Adventure|Animation|Children|Drama", "Up_(2009_film)", 8.3),
    ("Inside Out", 2015, "Adventure|Animation|Children|Comedy|Drama", "Inside_Out_(2015_film)", 8.1),
    ("Coco", 2017, "Adventure|Animation|Children|Fantasy|Musical", "Coco_(2017_film)", 8.4),
    ("Shrek", 2001, "Adventure|Animation|Children|Comedy|Fantasy", "Shrek", 7.9),
    ("The Lion King", 1994, "Adventure|Animation|Children|Drama|Musical", "The_Lion_King", 8.5),
    ("Frozen", 2013, "Adventure|Animation|Children|Fantasy|Musical", "Frozen_(2013_film)", 7.4),
    ("Spirited Away", 2001, "Adventure|Animation|Fantasy", "Spirited_Away", 8.6),
    ("My Neighbor Totoro", 1988, "Adventure|Animation|Children|Fantasy", "My_Neighbor_Totoro", 8.1),
    ("Your Name", 2016, "Animation|Drama|Fantasy|Romance", "Your_Name", 8.4),

    # ------------------------------------------------------------- Horror
    ("The Shining", 1980, "Drama|Horror|Thriller", "The_Shining_(film)", 8.4),
    ("The Exorcist", 1973, "Horror|Mystery", "The_Exorcist", 8.1),
    ("Psycho", 1960, "Horror|Mystery|Thriller", "Psycho_(1960_film)", 8.5),
    ("Get Out", 2017, "Horror|Mystery|Thriller", "Get_Out", 7.8),
    ("Hereditary", 2018, "Drama|Horror|Mystery", "Hereditary_(film)", 7.3),
    ("A Quiet Place", 2018, "Drama|Horror|Sci-Fi|Thriller", "A_Quiet_Place_(film)", 7.5),
    ("The Conjuring", 2013, "Horror|Mystery|Thriller", "The_Conjuring", 7.5),
    ("It", 2017, "Horror|Thriller", "It_(2017_film)", 7.3),
    ("Train to Busan", 2016, "Action|Horror|Thriller", "Train_to_Busan", 7.6),

    # --------------------------------------------------- Comedy and the rest
    ("Groundhog Day", 1993, "Comedy|Fantasy|Romance", "Groundhog_Day_(film)", 8.0),
    ("The Truman Show", 1998, "Comedy|Drama|Sci-Fi", "The_Truman_Show", 8.2),
    ("The Grand Budapest Hotel", 2014, "Adventure|Comedy|Drama", "The_Grand_Budapest_Hotel", 8.1),
    ("Superbad", 2007, "Comedy", "Superbad_(film)", 7.6),
    ("The Hangover", 2009, "Comedy", "The_Hangover", 7.7),
    ("Knives Out", 2019, "Comedy|Crime|Mystery", "Knives_Out", 7.9),
    ("La La Land", 2016, "Comedy|Drama|Musical|Romance", "La_La_Land", 8.0),
    ("Barbie", 2023, "Adventure|Comedy|Fantasy", "Barbie_(film)", 6.8),
    ("Top Gun: Maverick", 2022, "Action|Drama", "Top_Gun:_Maverick", 8.2),
    ("John Wick", 2014, "Action|Crime|Thriller", "John_Wick_(film)", 7.4),
    ("Skyfall", 2012, "Action|Adventure|Thriller", "Skyfall", 7.8),
    ("Casino Royale", 2006, "Action|Adventure|Thriller", "Casino_Royale_(2006_film)", 8.0),
    ("The Bourne Identity", 2002, "Action|Mystery|Thriller", "The_Bourne_Identity_(2002_film)", 7.9),
    ("Sicario", 2015, "Action|Crime|Drama|Thriller", "Sicario_(2015_film)", 7.6),
    ("Drive", 2011, "Crime|Drama|Thriller", "Drive_(2011_film)", 7.8),
    ("Baby Driver", 2017, "Action|Crime|Musical", "Baby_Driver", 7.6),
    ("Mission: Impossible", 1996, "Action|Adventure|Thriller", "Mission:_Impossible_(film)", 7.2),
    ("The Good, the Bad and the Ugly", 1966, "Adventure|Western", "The_Good,_the_Bad_and_the_Ugly", 8.8),
    ("Once Upon a Time in the West", 1968, "Drama|Western", "Once_Upon_a_Time_in_the_West", 8.5),
    ("Singin' in the Rain", 1952, "Comedy|Musical|Romance", "Singin'_in_the_Rain", 8.3),
    ("Rear Window", 1954, "Mystery|Thriller", "Rear_Window", 8.5),
    ("Chinatown", 1974, "Drama|Film-Noir|Mystery", "Chinatown_(1974_film)", 8.2),
    ("The Third Man", 1949, "Film-Noir|Mystery|Thriller", "The_Third_Man", 8.1),
    ("Double Indemnity", 1944, "Crime|Drama|Film-Noir", "Double_Indemnity", 8.3),
    ("Apocalypse Now", 1979, "Drama|War", "Apocalypse_Now", 8.4),
    ("Full Metal Jacket", 1987, "Drama|War", "Full_Metal_Jacket", 8.3),
    ("Jaws", 1975, "Adventure|Horror|Thriller", "Jaws_(film)", 8.1),
    ("Raiders of the Lost Ark", 1981, "Action|Adventure", "Raiders_of_the_Lost_Ark", 8.4),
    ("2001: A Space Odyssey", 1968, "Adventure|Drama|Sci-Fi", "2001:_A_Space_Odyssey_(film)", 8.3),
)


def entries() -> tuple[CatalogueEntry, ...]:
    """Return the catalogue. A function so callers cannot mutate the tuple."""
    return CATALOGUE


def size() -> int:
    """Number of curated films available."""
    return len(CATALOGUE)
