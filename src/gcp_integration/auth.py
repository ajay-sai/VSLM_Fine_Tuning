"""GCP Authentication Module.

Handles Google OAuth2 authentication flow and credential management.
"""

import logging
import os
from pathlib import Path
from typing import Optional
import json

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from google.auth.transport.requests import Request
from google.oauth2 import service_account

logger = logging.getLogger(__name__)


class GCPAuthenticator:
    """Manages GCP authentication using OAuth2 and service accounts."""
    
    # OAuth2 scopes required for GCP operations
    SCOPES = [
        'https://www.googleapis.com/auth/compute',
        'https://www.googleapis.com/auth/cloud-platform',
        'https://www.googleapis.com/auth/devstorage.full_control',
    ]
    
    def __init__(
        self,
        client_secrets_file: Optional[str] = None,
        service_account_file: Optional[str] = None,
        credentials_dir: str = ".gcp_credentials"
    ):
        """Initialize GCP Authenticator.
        
        Args:
            client_secrets_file: Path to OAuth2 client secrets JSON file
            service_account_file: Path to service account key JSON file
            credentials_dir: Directory to store user credentials
        """
        self.client_secrets_file = client_secrets_file
        self.service_account_file = service_account_file
        self.credentials_dir = Path(credentials_dir)
        self.credentials_dir.mkdir(exist_ok=True)
        self._credentials: Optional[Credentials] = None
        
    def authenticate_with_oauth(
        self,
        port: int = 8080,
        redirect_uri: Optional[str] = None
    ) -> Credentials:
        """Authenticate user via OAuth2 flow.
        
        Args:
            port: Port for OAuth callback server
            redirect_uri: Custom redirect URI (defaults to localhost)
            
        Returns:
            Google OAuth2 credentials
            
        Raises:
            ValueError: If client secrets file is not provided
            RuntimeError: If authentication fails
        """
        if not self.client_secrets_file:
            raise ValueError("client_secrets_file is required for OAuth authentication")
            
        if not os.path.exists(self.client_secrets_file):
            raise ValueError(f"Client secrets file not found: {self.client_secrets_file}")
        
        logger.info("Starting OAuth2 authentication flow...")
        
        # Check for existing valid credentials
        token_file = self.credentials_dir / "token.json"
        if token_file.exists():
            creds = Credentials.from_authorized_user_file(str(token_file), self.SCOPES)
            if creds and creds.valid:
                logger.info("Using existing valid credentials")
                self._credentials = creds
                return creds
            elif creds and creds.expired and creds.refresh_token:
                logger.info("Refreshing expired credentials")
                creds.refresh(Request())
                self._save_credentials(creds)
                self._credentials = creds
                return creds
        
        # Create new OAuth flow
        try:
            flow = Flow.from_client_secrets_file(
                self.client_secrets_file,
                scopes=self.SCOPES,
                redirect_uri=redirect_uri or f"http://localhost:{port}"
            )
            
            # Generate authorization URL
            auth_url, _ = flow.authorization_url(
                access_type='offline',
                include_granted_scopes='true',
                prompt='consent'
            )
            
            logger.info(f"Please visit this URL to authorize the application: {auth_url}")
            
            # Note: In a real implementation, you would:
            # 1. Open browser with auth_url
            # 2. Start local server to receive callback
            # 3. Exchange code for credentials
            # For now, we'll provide instructions for manual flow
            
            raise RuntimeError(
                "OAuth flow requires user interaction. "
                "Please implement browser-based authentication in your application."
            )
            
        except Exception as e:
            logger.error(f"OAuth authentication failed: {e}")
            raise RuntimeError(f"Authentication failed: {e}")
    
    def authenticate_with_service_account(self) -> service_account.Credentials:
        """Authenticate using service account credentials.
        
        Returns:
            Service account credentials
            
        Raises:
            ValueError: If service account file is not provided or invalid
        """
        if not self.service_account_file:
            raise ValueError("service_account_file is required for service account authentication")
            
        if not os.path.exists(self.service_account_file):
            raise ValueError(f"Service account file not found: {self.service_account_file}")
        
        try:
            logger.info("Authenticating with service account...")
            creds = service_account.Credentials.from_service_account_file(
                self.service_account_file,
                scopes=self.SCOPES
            )
            logger.info("Service account authentication successful")
            return creds
            
        except Exception as e:
            logger.error(f"Service account authentication failed: {e}")
            raise ValueError(f"Invalid service account file: {e}")
    
    def get_credentials(self) -> Optional[Credentials]:
        """Get current credentials.
        
        Returns:
            Current credentials or None if not authenticated
        """
        return self._credentials
    
    def is_authenticated(self) -> bool:
        """Check if user is authenticated.
        
        Returns:
            True if authenticated with valid credentials
        """
        if self._credentials is None:
            # Try to load from saved token
            token_file = self.credentials_dir / "token.json"
            if token_file.exists():
                try:
                    self._credentials = Credentials.from_authorized_user_file(
                        str(token_file), self.SCOPES
                    )
                except Exception as e:
                    logger.warning(f"Failed to load saved credentials: {e}")
                    return False
        
        if self._credentials:
            if self._credentials.expired and self._credentials.refresh_token:
                try:
                    self._credentials.refresh(Request())
                    self._save_credentials(self._credentials)
                except Exception as e:
                    logger.warning(f"Failed to refresh credentials: {e}")
                    return False
            return self._credentials.valid
        
        return False
    
    def logout(self):
        """Clear stored credentials."""
        token_file = self.credentials_dir / "token.json"
        if token_file.exists():
            token_file.unlink()
        self._credentials = None
        logger.info("Logged out successfully")
    
    def _save_credentials(self, credentials: Credentials):
        """Save credentials to file.
        
        Args:
            credentials: Credentials to save
        """
        token_file = self.credentials_dir / "token.json"
        with open(token_file, 'w') as f:
            f.write(credentials.to_json())
        logger.debug("Credentials saved")
    
    def get_project_id(self) -> Optional[str]:
        """Get GCP project ID from credentials.
        
        Returns:
            Project ID if available, None otherwise
        """
        if self.service_account_file and os.path.exists(self.service_account_file):
            try:
                with open(self.service_account_file) as f:
                    data = json.load(f)
                    return data.get('project_id')
            except Exception as e:
                logger.warning(f"Could not extract project ID: {e}")
        
        return None
