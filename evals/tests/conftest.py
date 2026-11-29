from unittest.mock import Mock

import dotenv

# Importing the app (via settings) would load the local secrets file. Tests must
# never read it, so this runs before any test module is imported.
dotenv.load_dotenv = Mock(return_value=False)
