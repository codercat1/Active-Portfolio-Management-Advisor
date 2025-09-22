from pathlib import Path

def combine_project_files(root_dir='.', output='combined_project.txt', dirs=['src', 'config', 'tools']):
    # Get all .py files recursively from specified directories
    py_files = []
    for dir_name in dirs:
        dir_path = Path(root_dir) / dir_name
        if dir_path.exists():
            py_files.extend(dir_path.rglob('*.py'))
    
    # Also include YAML files from config directory
    config_path = Path(root_dir) / 'config'
    if config_path.exists():
        py_files.extend(config_path.glob('*.yaml'))
        py_files.extend(config_path.glob('*.yml'))
    
    with open(output, 'w', encoding='utf-8') as outfile:
        for py_file in sorted(py_files):
            # Write file path as comment
            outfile.write(f'\n# filepath: {py_file}\n')
            # Write file contents
            outfile.write(py_file.read_text(encoding='utf-8'))
            outfile.write('\n\n' + '#'*80 + '\n\n')

if __name__ == '__main__':
    combine_project_files()
    print("Project files combined successfully!")