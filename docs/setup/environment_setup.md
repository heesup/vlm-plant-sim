# Setup Instructions

## Adding the Digital-Crops Submodule

The Digital-Crops submodule is a C++ project that simulates plant architecture from XML to images. It's essential for generating synthetic training data.

### Prerequisites

- Git with submodule support
- Access credentials to the GEMINI-Breeding GitHub organization
- SSH key configured OR GitHub personal access token

### Method 1: Using SSH (Recommended)

If you have SSH keys configured with GitHub:

```bash
# Navigate to the repository root
cd Image2PlantArchitecture_v2

# Add the submodule using SSH
git submodule add git@github.com:GEMINI-Breeding/Digital-Crops.git Digital-Crops

# Initialize and update the submodule
git submodule update --init --recursive

# Commit the submodule addition
git add .gitmodules Digital-Crops
git commit -m "Add Digital-Crops submodule"
```

### Method 2: Using HTTPS with Personal Access Token

If you prefer HTTPS and have a personal access token:

```bash
# Navigate to the repository root
cd Image2PlantArchitecture_v2

# Add the submodule using HTTPS
git submodule add https://github.com/GEMINI-Breeding/Digital-Crops.git Digital-Crops

# Git will prompt for credentials - use your GitHub username and PAT

# Initialize and update the submodule
git submodule update --init --recursive

# Commit the submodule addition
git add .gitmodules Digital-Crops
git commit -m "Add Digital-Crops submodule"
```

### Method 3: Using Token in URL (For Automation)

For CI/CD or automated setups:

```bash
# Replace YOUR_TOKEN with your actual GitHub token
git submodule add https://YOUR_TOKEN@github.com/GEMINI-Breeding/Digital-Crops.git Digital-Crops
git submodule update --init --recursive
```

### Verifying the Submodule

After adding the submodule, verify it's properly configured:

```bash
# Check submodule status
git submodule status

# List files in the Digital-Crops directory
ls -la Digital-Crops/

# Check the .gitmodules file
cat .gitmodules
```

You should see something like:
```
[submodule "Digital-Crops"]
    path = Digital-Crops
    url = https://github.com/GEMINI-Breeding/Digital-Crops.git
```

### Building Digital-Crops

Once the submodule is added, you'll need to build the C++ project. See `Digital-Crops/README.md` for specific build instructions. Typically:

```bash
cd Digital-Crops
mkdir build
cd build
cmake ..
make
```

### Updating the Submodule Later

To update Digital-Crops to the latest version:

```bash
# Navigate to the submodule
cd Digital-Crops

# Pull the latest changes
git pull origin main

# Navigate back to the root
cd ..

# Commit the submodule update
git add Digital-Crops
git commit -m "Update Digital-Crops submodule"
```

## Cloning with Submodules (For New Users)

Once the submodule is added to the repository, new users can clone with all submodules:

```bash
# Clone with all submodules
git clone --recursive https://github.com/GEMINI-Breeding/Image2PlantArchitecture_v2.git

# Or if already cloned, initialize submodules
git submodule update --init --recursive
```

## Troubleshooting

### Authentication Issues

If you get authentication errors:

1. **Check your credentials**: Make sure your GitHub credentials are valid
2. **Use SSH instead of HTTPS**: Configure SSH keys for easier authentication
3. **Check organization access**: Verify you're a member of GEMINI-Breeding organization

### Submodule Not Found

If the submodule directory is empty:

```bash
git submodule update --init --recursive
```

### Permission Denied

If you get "Permission denied" errors:

1. Check you have access to the GEMINI-Breeding/Digital-Crops repository
2. Verify your SSH keys are properly configured: `ssh -T git@github.com`
3. Or use HTTPS with a personal access token

## Additional Resources

- [Git Submodules Documentation](https://git-scm.com/book/en/v2/Git-Tools-Submodules)
- [GitHub Authentication](https://docs.github.com/en/authentication)
- [SSH Key Setup](https://docs.github.com/en/authentication/connecting-to-github-with-ssh)
