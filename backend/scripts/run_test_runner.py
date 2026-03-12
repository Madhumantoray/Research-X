import sys
import runpy
import os

# Ensure backend package is importable by inserting an absolute path to the backend folder
backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

if __name__ == '__main__':
    # Execute the test module file directly so it runs as if __main__
    runpy.run_path(os.path.join(os.path.dirname(__file__), 'test_search_translation.py'), run_name='__main__')
